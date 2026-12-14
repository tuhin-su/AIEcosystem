use crate::config::{EngineConfig, ModelProfile};
use crate::hardware::{
    GamingStatus, HardwareProfile, LiveGpuTelemetry, check_gaming_and_power_with_vram,
    current_free_vram_mib, query_gpu_compute_vram_by_pid, query_live_gpu_telemetry,
};
use anyhow::{Context, Result, bail};
use base64::Engine;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use sysinfo::{ProcessesToUpdate, System};
use tokio::sync::broadcast;

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestFile {
    pub runtimes: Option<ManifestRuntimes>,
    pub lifecycle: Option<ManifestLifecycle>,
    pub models: Vec<ManifestModel>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestRuntimes {
    pub llama_dir: Option<String>,
    pub llama_server: Option<String>,
    pub llama_ocr2_dir: Option<String>,
    pub llama_ocr2_server: Option<String>,
    pub stable_diffusion_cli: Option<String>,
    pub onnxruntime_lib: Option<String>,
}

pub const DEFAULT_IDLE_UNLOAD_SECS: u64 = 180;

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestLifecycle {
    pub primary_model: Option<String>,
    pub always_load_when_idle: Option<bool>,
    pub idle_unload_secs: Option<u64>,
    pub gaming_poll_interval_secs: Option<u64>,
    pub gaming_vram_trigger_mib: Option<u64>,
    pub gaming_reload_cooldown_secs: Option<u64>,
    pub min_free_vram_for_reload_mib: Option<u64>,
    pub gaming_process_hints: Option<Vec<String>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestModel {
    pub id: String,
    #[serde(default = "enabled_by_default")]
    pub enabled: bool,
    pub backend: Option<String>,
    pub path: String,
    pub mmproj_path: Option<String>,
    pub vae_path: Option<String>,
    pub encoder_model_id: Option<String>,
    pub prompt_model_id: Option<String>,
    pub purpose: Option<String>,
    #[serde(default)]
    pub size_mib: f64,
    pub mmproj_size_mib: Option<f64>,
    #[serde(default = "default_tier")]
    pub tier: String,
    #[allow(dead_code)]
    pub capabilities: Option<Vec<String>>,
    pub recommended_ctx: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub kv_in_ram: Option<bool>,
    pub kv_cache_type: Option<String>,
}

fn enabled_by_default() -> bool {
    true
}

fn default_tier() -> String {
    "on_demand".to_string()
}

impl ManifestModel {
    pub fn supports(&self, capability: &str) -> bool {
        self.capabilities
            .as_ref()
            .is_some_and(|capabilities| capabilities.iter().any(|item| item == capability))
    }

    pub fn is_thinking_model(&self) -> bool {
        self.supports("thinking")
            || self.supports("deep_reasoning")
            || self.supports("heavy_reasoning")
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineRuntimeStatus {
    pub active_gpu_model: Option<String>,
    pub always_load_when_idle: bool,
    pub idle_unload_secs: u64,
    pub idle_for_secs: Option<u64>,
    pub gaming_mode: bool,
    pub gaming_reason: Option<String>,
    pub on_ac_power: bool,
    pub warnings: Vec<String>,
}

/// Ephemeral live-only event emitted over `/v1/debug/stream` (never stored on disk or retained as past history).
#[derive(Debug, Clone, Serialize)]
pub struct LiveDebugEvent {
    pub ts: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LiveProcessEntry {
    pub pid: u32,
    pub name: String,
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    pub rss_mib: u64,
    pub vram_mib: u64,
    pub cpu_pct: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct LivePsSnapshot {
    pub ts: String,
    pub primary_model: String,
    pub configured_primary: String,
    pub active_model: Option<String>,
    pub active_op: Option<String>,
    pub active_requests: usize,
    pub always_load_when_idle: bool,
    pub idle_unload_secs: u64,
    pub idle_for_secs: Option<u64>,
    pub gaming_mode: bool,
    pub gaming_reason: Option<String>,
    pub host_cpu_pct: f32,
    pub host_ram_used_mib: u64,
    pub host_ram_total_mib: u64,
    pub gpus: Vec<LiveGpuTelemetry>,
    pub processes: Vec<LiveProcessEntry>,
}

pub struct ImageGenerationResult {
    pub output_path: PathBuf,
    pub bytes: Vec<u8>,
    pub model_chain: Vec<String>,
}

pub struct ImageUpscaleResult {
    pub output_path: PathBuf,
    pub bytes: Vec<u8>,
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
}

struct ManagedChild {
    model_id: String,
    #[allow(dead_code)]
    port: u16,
    child: Child,
}

pub struct EphemeralServerHandle(Option<ManagedChild>);

impl Drop for EphemeralServerHandle {
    fn drop(&mut self) {
        if let Some(mut mc) = self.0.take() {
            let _ = mc.child.kill();
            let _ = mc.child.wait();
        }
    }
}

pub struct OwnedInferenceGuard(Arc<ModelSupervisor>);

impl OwnedInferenceGuard {
    fn new(supervisor: Arc<ModelSupervisor>) -> Self {
        supervisor.active_inference_count.fetch_add(1, Ordering::SeqCst);
        Self(supervisor)
    }
}

impl Drop for OwnedInferenceGuard {
    fn drop(&mut self) {
        self.0.active_inference_count.fetch_sub(1, Ordering::SeqCst);
        *self.0.gaming_last_used_at.lock().unwrap() = Some(Instant::now());
    }
}

pub struct OwnedChatLease {
    _gate: tokio::sync::OwnedMutexGuard<()>,
    _inference: OwnedInferenceGuard,
    _ephemeral: Option<EphemeralServerHandle>,
}

pub enum OpenAiChatResponse {
    Json(Value),
    Stream {
        response: reqwest::Response,
        lease: OwnedChatLease,
    },
    UpstreamError {
        status: u16,
        body: Value,
    },
}

pub struct ModelSupervisor {
    pub root_dir: PathBuf,
    pub manifest: ManifestFile,
    pub hardware: HardwareProfile,
    pub single_model_mode: bool,
    pub always_load_when_idle: bool,
    pub idle_unload_secs: u64,
    pub disable_thinking: bool,
    pub concise_responses: bool,
    pub primary_model_id: String,
    active_primary_override: Mutex<Option<String>>,
    pub primary_port: u16,
    pub operation_gate: Arc<tokio::sync::Mutex<()>>,
    http: Client,
    gpu_proc: Mutex<Option<ManagedChild>>,
    attached_external_gpu: Mutex<bool>,
    gaming_active: Mutex<bool>,
    gaming_reason: Mutex<Option<String>>,
    gaming_ended_at: Mutex<Option<Instant>>,
    gaming_last_used_at: Mutex<Option<Instant>>,
    active_inference_count: AtomicUsize,
    on_ac_power: Mutex<bool>,
    warnings: Mutex<Vec<String>>,
    debug_tx: broadcast::Sender<LiveDebugEvent>,
    live_active_op: Mutex<Option<String>>,
    live_sys: Mutex<System>,
}

struct InferenceGuard<'a>(&'a ModelSupervisor);

impl Drop for InferenceGuard<'_> {
    fn drop(&mut self) {
        self.0.active_inference_count.fetch_sub(1, Ordering::SeqCst);
        *self.0.gaming_last_used_at.lock().unwrap() = Some(Instant::now());
        self.0.live_active_op.lock().unwrap().take();
    }
}

pub fn load_effective_manifest(
    root_dir: &Path,
    config: &EngineConfig,
) -> Result<(ManifestFile, String)> {
    let full_manifest = if config.manifest_path.is_absolute() {
        config.manifest_path.clone()
    } else {
        root_dir.join(&config.manifest_path)
    };
    let raw = std::fs::read_to_string(&full_manifest)
        .with_context(|| format!("Failed to read {}", full_manifest.display()))?;
    let mut manifest: ManifestFile = toml::from_str(&raw)?;

    for (id, override_cfg) in &config.models {
        if let Some(model) = manifest.models.iter_mut().find(|m| m.id == *id) {
            if let Some(enabled) = override_cfg.enabled {
                model.enabled = enabled;
            }
            if let Some(ref backend) = override_cfg.backend {
                model.backend = Some(backend.clone());
            }
            if let Some(ref path) = override_cfg.path {
                model.path = path.clone();
            }
            if let Some(ref mmproj_path) = override_cfg.mmproj_path {
                model.mmproj_path = (!mmproj_path.trim().is_empty()).then(|| mmproj_path.clone());
            }
            if let Some(ref vae_path) = override_cfg.vae_path {
                model.vae_path = (!vae_path.trim().is_empty()).then(|| vae_path.clone());
            }
            if let Some(ref encoder_id) = override_cfg.encoder_model_id {
                model.encoder_model_id =
                    (!encoder_id.trim().is_empty()).then(|| encoder_id.clone());
            }
            if let Some(ref prompt_id) = override_cfg.prompt_model_id {
                model.prompt_model_id = (!prompt_id.trim().is_empty()).then(|| prompt_id.clone());
            }
            if let Some(ref purpose) = override_cfg.purpose {
                model.purpose = (!purpose.trim().is_empty()).then(|| purpose.clone());
            }
            if let Some(size_mib) = override_cfg.size_mib {
                model.size_mib = size_mib;
            }
            if let Some(mmproj_size_mib) = override_cfg.mmproj_size_mib {
                model.mmproj_size_mib = Some(mmproj_size_mib);
            }
            if let Some(ref tier) = override_cfg.tier {
                model.tier = tier.clone();
            }
            if let Some(ref capabilities) = override_cfg.capabilities {
                model.capabilities = Some(capabilities.clone());
            }
            if let Some(recommended_ctx) = override_cfg.recommended_ctx {
                model.recommended_ctx = Some(recommended_ctx);
            }
            if let Some(gpu_layers) = override_cfg.gpu_layers {
                model.gpu_layers = Some(gpu_layers);
            }
            if let Some(kv_in_ram) = override_cfg.kv_in_ram {
                model.kv_in_ram = Some(kv_in_ram);
            }
            if let Some(ref kv_cache_type) = override_cfg.kv_cache_type {
                model.kv_cache_type =
                    (!kv_cache_type.trim().is_empty()).then(|| kv_cache_type.clone());
            }
        } else if let Some(ref path) = override_cfg.path {
            manifest.models.push(ManifestModel {
                id: id.clone(),
                enabled: override_cfg.enabled.unwrap_or(true),
                backend: override_cfg.backend.clone(),
                path: path.clone(),
                mmproj_path: override_cfg
                    .mmproj_path
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                vae_path: override_cfg
                    .vae_path
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                encoder_model_id: override_cfg
                    .encoder_model_id
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                prompt_model_id: override_cfg
                    .prompt_model_id
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                purpose: override_cfg.purpose.clone(),
                size_mib: override_cfg.size_mib.unwrap_or(0.0),
                mmproj_size_mib: override_cfg.mmproj_size_mib,
                tier: override_cfg
                    .tier
                    .clone()
                    .unwrap_or_else(default_tier),
                capabilities: override_cfg.capabilities.clone(),
                recommended_ctx: override_cfg.recommended_ctx,
                gpu_layers: override_cfg.gpu_layers,
                kv_in_ram: override_cfg.kv_in_ram,
                kv_cache_type: override_cfg.kv_cache_type.clone(),
            });
        } else {
            tracing::warn!(
                "Config override references unknown model '{id}' without a 'path'; ignoring"
            );
        }
    }

    if let Some(ref enabled_allowlist) = config.enabled_models {
        for model in &mut manifest.models {
            if !enabled_allowlist.iter().any(|id| id == &model.id) {
                model.enabled = false;
            }
        }
    }
    for disabled_id in &config.disabled_models {
        if let Some(model) = manifest.models.iter_mut().find(|m| m.id == *disabled_id) {
            model.enabled = false;
        }
    }

    let primary_model_id = config
        .primary_model
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .or_else(|| {
            manifest
                .lifecycle
                .as_ref()
                .and_then(|lifecycle| lifecycle.primary_model.as_deref())
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .map(str::to_string)
        })
        .or_else(|| {
            manifest
                .models
                .iter()
                .find(|model| {
                    model.enabled && model.tier == "always_on_gpu" && model.supports("chat")
                })
                .map(|model| model.id.clone())
        })
        .or_else(|| {
            manifest
                .models
                .iter()
                .find(|model| model.enabled && model.supports("chat"))
                .map(|model| model.id.clone())
        })
        .context("Configure an enabled primary chat model in models/manifest.toml or config/config.json")?;

    let primary = manifest
        .models
        .iter()
        .find(|model| model.id == primary_model_id)
        .with_context(|| format!("Primary model '{primary_model_id}' is not registered"))?;
    if !primary.enabled || !primary.supports("chat") {
        bail!(
            "Primary model '{primary_model_id}' must be enabled and support the 'chat' capability"
        );
    }
    if !matches!(
        primary.backend.as_deref().unwrap_or("llama"),
        "llama" | "llama_ocr2"
    ) {
        bail!(
            "Primary model '{primary_model_id}' must use a chat-capable llama backend"
        );
    }

    if config.single_model_mode {
        for model in &mut manifest.models {
            if model.id != primary_model_id {
                model.enabled = false;
            }
        }
    }

    Ok((manifest, primary_model_id))
}

impl ModelSupervisor {
    pub fn load(
        root_dir: PathBuf,
        config: &EngineConfig,
        hardware: HardwareProfile,
    ) -> Result<Arc<Self>> {
        let (manifest, primary_model_id) = load_effective_manifest(&root_dir, config)?;
        let single_model_mode = config.single_model_mode;
        let lc = manifest.lifecycle.as_ref();
        let always_load_when_idle = config
            .always_load_when_idle
            .or_else(|| lc.and_then(|l| l.always_load_when_idle))
            .unwrap_or(false);
        let idle_unload_secs = config
            .idle_unload_secs
            .or_else(|| lc.and_then(|l| l.idle_unload_secs))
            .unwrap_or(DEFAULT_IDLE_UNLOAD_SECS);
        let concise_responses = config.concise_responses.unwrap_or(false);
        let disable_thinking = config.disable_thinking.unwrap_or(concise_responses);

        let mut init_warnings = Vec::new();
        for m in &manifest.models {
            if !m.enabled {
                continue;
            }
            let main_path = resolve_under_root(&root_dir, &m.path);
            if !main_path.is_file() {
                continue;
            }
            if matches!(
                m.backend.as_deref().unwrap_or("llama"),
                "llama" | "llama_ocr2"
            ) && (m.tier == "always_on_gpu" || m.tier == "on_demand")
            {
                let (size_mib, mmproj_mib) = effective_model_sizes(&root_dir, m);
                let fit = hardware.assess_model_fit(
                    &m.id,
                    size_mib,
                    mmproj_mib,
                    single_model_mode,
                );
                if let Some(w) = fit.warning {
                    init_warnings.push(w);
                }
            }
        }

        let (debug_tx, _) = broadcast::channel(256);
        let mut live_sys = System::new();
        live_sys.refresh_memory();
        live_sys.refresh_cpu_usage();
        live_sys.refresh_processes(ProcessesToUpdate::All, true);

        Ok(Arc::new(Self {
            root_dir,
            manifest,
            hardware,
            single_model_mode,
            always_load_when_idle,
            idle_unload_secs,
            disable_thinking,
            concise_responses,
            primary_model_id,
            active_primary_override: Mutex::new(None),
            primary_port: 18081,
            operation_gate: Arc::new(tokio::sync::Mutex::new(())),
            http: Client::builder()
                .tcp_nodelay(true)
                .pool_max_idle_per_host(0)
                .timeout(Duration::from_secs(600))
                .build()?,
            gpu_proc: Mutex::new(None),
            attached_external_gpu: Mutex::new(false),
            gaming_active: Mutex::new(false),
            gaming_reason: Mutex::new(None),
            gaming_ended_at: Mutex::new(None),
            gaming_last_used_at: Mutex::new(None),
            active_inference_count: AtomicUsize::new(0),
            on_ac_power: Mutex::new(true),
            warnings: Mutex::new(init_warnings),
            debug_tx,
            live_active_op: Mutex::new(None),
            live_sys: Mutex::new(live_sys),
        }))
    }

    pub fn configured_primary_model_id(&self) -> String {
        self.primary_model_id.clone()
    }

    pub fn primary_model_id(&self) -> String {
        self.active_primary_override
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| self.primary_model_id.clone())
    }

    /// Promotes any available chat-capable model named in a request to act as the
    /// active primary model until the engine unloads on idle or switches again.
    pub fn activate_request_primary(&self, model_id: &str) {
        let Some(model) = self.find_available_model(model_id) else {
            return;
        };
        let is_chat_llama = matches!(
            model.backend.as_deref().unwrap_or("llama"),
            "llama" | "llama_ocr2"
        ) && model.supports("chat");
        if !is_chat_llama {
            return;
        }
        let next = (model.id != self.primary_model_id).then(|| model.id.clone());
        let mut guard = self.active_primary_override.lock().unwrap();
        if *guard != next {
            if let Some(ref active) = next {
                tracing::info!("Request named model '{active}'; promoting it to act as active primary");
                self.emit_live_event(
                    "PRIMARY",
                    Some(active),
                    "Promoted named model to act as active primary",
                );
            } else {
                tracing::info!("Restored configured primary model '{}'", self.primary_model_id);
            }
            *guard = next;
        }
    }

    pub fn export_model_profile(&self, model_id: &str, set_as_primary: bool) -> Result<ModelProfile> {
        let model = self
            .find_model(model_id)
            .with_context(|| format!("Model '{model_id}' is not registered"))?;
        let (size_mib, mmproj_size_mib) = effective_model_sizes(&self.root_dir, model);
        Ok(ModelProfile {
            schema_version: 1,
            id: model.id.clone(),
            backend: model.backend.clone(),
            path: model.path.clone(),
            mmproj_path: model.mmproj_path.clone(),
            vae_path: model.vae_path.clone(),
            encoder_model_id: model.encoder_model_id.clone(),
            prompt_model_id: model.prompt_model_id.clone(),
            purpose: model.purpose.clone(),
            size_mib: (size_mib > 0.0).then_some(size_mib),
            mmproj_size_mib: (mmproj_size_mib > 0.0).then_some(mmproj_size_mib),
            tier: Some(model.tier.clone()),
            capabilities: model.capabilities.clone(),
            recommended_ctx: model.recommended_ctx,
            gpu_layers: model.gpu_layers,
            kv_in_ram: model.kv_in_ram,
            kv_cache_type: model.kv_cache_type.clone(),
            set_as_primary: set_as_primary.then_some(true),
        })
    }

    pub fn is_model_enabled(&self, model: &ManifestModel) -> bool {
        model.enabled
    }

    pub fn find_model(&self, id: &str) -> Option<&ManifestModel> {
        self.manifest
            .models
            .iter()
            .find(|model| model.id == id && model.enabled)
    }

    pub fn model_assets_exist(&self, model: &ManifestModel) -> bool {
        let main_path = self.resolve_rel_path(&model.path);
        if !main_path.is_file()
            || model
                .mmproj_path
                .as_deref()
                .is_some_and(|path| !self.resolve_rel_path(path).is_file())
            || model
                .vae_path
                .as_deref()
                .is_some_and(|path| !self.resolve_rel_path(path).is_file())
        {
            return false;
        }
        if model.backend.as_deref() == Some("stable_diffusion")
            && model.supports("image_generation")
            && (model.vae_path.is_none() || model.encoder_model_id.is_none())
        {
            return false;
        }
        if let Some(encoder_id) = model.encoder_model_id.as_deref() {
            let Some(encoder) = self.find_model(encoder_id) else {
                return false;
            };
            if !self.resolve_rel_path(&encoder.path).is_file()
                || encoder
                    .mmproj_path
                    .as_deref()
                    .is_some_and(|path| !self.resolve_rel_path(path).is_file())
            {
                return false;
            }
        }
        true
    }

    pub fn model_is_available(&self, model: &ManifestModel) -> bool {
        model.enabled && self.model_assets_exist(model) && self.runtime_backend_ready(model)
    }

    pub fn available_models(&self) -> impl Iterator<Item = &ManifestModel> {
        self.manifest
            .models
            .iter()
            .filter(|model| self.model_is_available(model))
    }

    pub fn find_available_model(&self, id: &str) -> Option<&ManifestModel> {
        self.available_models().find(|model| model.id == id)
    }

    pub fn explain_unavailable_model(&self, id: &str) -> String {
        let Some(model) = self.manifest.models.iter().find(|model| model.id == id) else {
            return format!("Unknown model id '{id}'");
        };
        if !model.enabled {
            return format!("Model '{id}' is disabled in configuration");
        }
        if !self.model_assets_exist(model) {
            return format!("Model '{id}' is unavailable because required model files are missing");
        }
        if !self.runtime_backend_ready(model) {
            return format!(
                "Model '{id}' is unavailable because backend '{}' runtime is not ready",
                model.backend.as_deref().unwrap_or("llama")
            );
        }
        format!("Model '{id}' is unavailable")
    }

    pub fn default_model_for_capability(&self, capability: &str) -> Result<String> {
        if let Some(primary) = self.find_available_model(&self.primary_model_id)
            && primary.supports(capability)
        {
            return Ok(primary.id.clone());
        }
        if let Some(model) = self
            .available_models()
            .find(|model| model.supports(capability))
        {
            return Ok(model.id.clone());
        }
        let matching = self
            .manifest
            .models
            .iter()
            .filter(|model| model.supports(capability))
            .collect::<Vec<_>>();
        if matching.is_empty() {
            bail!("No model configured with capability '{capability}'");
        }
        let enabled = matching
            .iter()
            .filter(|model| model.enabled)
            .map(|model| model.id.as_str())
            .collect::<Vec<_>>();
        if enabled.is_empty() {
            bail!("Capability '{capability}' is disabled in configuration");
        }
        bail!(
            "Model '{}' supporting '{capability}' is unavailable (missing model files or runtime)",
            enabled.join(", ")
        );
    }

    fn resolve_rel_path(&self, rel: &str) -> PathBuf {
        resolve_under_root(&self.root_dir, rel)
    }

    pub fn llama_server_bin(&self) -> PathBuf {
        let rel = self
            .manifest
            .runtimes
            .as_ref()
            .and_then(|r| r.llama_server.as_deref())
            .unwrap_or("runtimes/llama.cpp/llama-b13171/llama-server");
        self.resolve_rel_path(rel)
    }

    pub fn llama_lib_dir(&self) -> PathBuf {
        let rel = self
            .manifest
            .runtimes
            .as_ref()
            .and_then(|r| r.llama_dir.as_deref())
            .unwrap_or("runtimes/llama.cpp/llama-b13171");
        self.resolve_rel_path(rel)
    }

    fn llama_server_bin_for(&self, model: &ManifestModel) -> PathBuf {
        if model.backend.as_deref() == Some("llama_ocr2") {
            let rel = self
                .manifest
                .runtimes
                .as_ref()
                .and_then(|r| r.llama_ocr2_server.as_deref())
                .unwrap_or("runtimes/llama.cpp/llama-ocr2/bin/llama-server");
            self.resolve_rel_path(rel)
        } else {
            self.llama_server_bin()
        }
    }

    fn llama_lib_dir_for(&self, model: &ManifestModel) -> PathBuf {
        if model.backend.as_deref() == Some("llama_ocr2") {
            let rel = self
                .manifest
                .runtimes
                .as_ref()
                .and_then(|r| r.llama_ocr2_dir.as_deref())
                .unwrap_or("runtimes/llama.cpp/llama-ocr2");
            self.resolve_rel_path(rel).join("lib")
        } else {
            self.llama_lib_dir()
        }
    }

    pub fn stable_diffusion_cli_bin(&self) -> PathBuf {
        let rel = self
            .manifest
            .runtimes
            .as_ref()
            .and_then(|r| r.stable_diffusion_cli.as_deref())
            .unwrap_or("runtimes/stable-diffusion.cpp/sd-cli");
        self.resolve_rel_path(rel)
    }

    fn onnxruntime_library(&self) -> PathBuf {
        let rel = self
            .manifest
            .runtimes
            .as_ref()
            .and_then(|r| r.onnxruntime_lib.as_deref())
            .unwrap_or("runtimes/onnxruntime/lib/libonnxruntime.so");
        self.resolve_rel_path(rel)
    }

    pub fn resolve_asset(&self, rel: &str) -> PathBuf {
        self.resolve_rel_path(rel)
    }

    pub fn runtime_backend_ready(&self, model: &ManifestModel) -> bool {
        match model.backend.as_deref().unwrap_or("llama") {
            "llama" => self.llama_server_bin().is_file(),
            "llama_ocr2" => self.llama_server_bin_for(model).is_file(),
            "stable_diffusion" => self.stable_diffusion_cli_bin().is_file(),
            "onnx" => self.onnxruntime_library().is_file(),
            _ => false,
        }
    }

    pub fn ensure_gpu_model(&self, model_id: &str) -> Result<()> {
        self.ensure_gpu_model_with_offload(model_id, false)
    }

    /// Loads `model_id` (or attaches to `aieco serve`).
    /// Never blocks requests when Gaming Mode is active: measures live free VRAM,
    /// adapts `-ngl`/`-nkvo`, or offloads 100% to system RAM (`-dev none -ngl 0`).
    pub fn ensure_gpu_model_with_offload(
        &self,
        model_id: &str,
        force_cpu_only: bool,
    ) -> Result<()> {
        *self.gaming_last_used_at.lock().unwrap() = Some(Instant::now());
        let mut gaming_now = *self.gaming_active.lock().unwrap();
        if gaming_now {
            let fresh = self.check_gaming_now(true);
            let min_free = self
                .manifest
                .lifecycle
                .as_ref()
                .and_then(|l| l.min_free_vram_for_reload_mib)
                .unwrap_or(4500);
            if !fresh.active
                && (is_local_port_alive(self.primary_port)
                    || fresh.free_vram_mib >= min_free
                    || self.hardware.gpus.is_empty())
            {
                *self.gaming_active.lock().unwrap() = false;
                *self.gaming_reason.lock().unwrap() = None;
                *self.gaming_ended_at.lock().unwrap() = None;
                gaming_now = false;
            }
        }

        let target_id = model_id.to_string();

        if !force_cpu_only {
            let mut guard = self.gpu_proc.lock().unwrap();
            if let Some(ref mut running) = *guard
                && running.model_id == target_id
                && matches!(running.child.try_wait(), Ok(None))
                && is_local_port_alive(running.port)
            {
                return Ok(());
            }
        }

        if !force_cpu_only
            && self.gpu_proc.lock().unwrap().is_none()
            && is_local_port_alive(self.primary_port)
        {
            if target_id == self.primary_model_id() {
                *self.attached_external_gpu.lock().unwrap() = true;
                return Ok(());
            }
            bail!(
                "Cannot swap GPU model to '{target_id}' while background 'aieco serve' owns port {}. Stop 'aieco serve' first to swap models.",
                self.primary_port
            );
        }

        let model = self
            .find_available_model(&target_id)
            .with_context(|| self.explain_unavailable_model(&target_id))?
            .clone();

        // Evict previous GPU model before measuring live free VRAM so swapped models don't collide on CUDA memory.
        self.unload_gpu_model();
        std::thread::sleep(Duration::from_millis(120));
        let live_free = if force_cpu_only {
            Some(0)
        } else {
            current_free_vram_mib().or(gaming_now.then_some(0))
        };

        let (child, ctx, ngl, nkvo, cpu_only) = self.spawn_llama_on_port(
            &model,
            self.primary_port,
            gaming_now,
            live_free,
            force_cpu_only,
        )?;

        let loaded_id = model.id.clone();
        *self.gpu_proc.lock().unwrap() = Some(child);
        tracing::info!(
            "Loaded model '{loaded_id}' (ctx={ctx}, ngl={ngl}, nkvo={nkvo}, cpu_only={cpu_only}, gaming_mode={gaming_now})"
        );
        self.emit_live_event(
            "LOAD",
            Some(&loaded_id),
            format!(
                "port={} ctx={ctx} ngl={ngl} kv_ram={nkvo} cpu_only={cpu_only}",
                self.primary_port
            ),
        );
        Ok(())
    }

    fn spawn_llama_on_port(
        &self,
        model: &ManifestModel,
        port: u16,
        gaming_now: bool,
        live_free: Option<u64>,
        force_cpu_only: bool,
    ) -> Result<(ManagedChild, u32, i32, bool, bool)> {
        let (size_mib, mmproj_mib) = effective_model_sizes(&self.root_dir, model);
        let fit = self.hardware.assess_model_fit_with_vram(
            &model.id,
            size_mib,
            mmproj_mib,
            self.single_model_mode,
            live_free,
            force_cpu_only,
        );
        if !fit.runnable {
            bail!(
                "{}",
                fit.warning
                    .unwrap_or_else(|| "Model too heavy for host hardware".into())
            );
        }

        let bin = self.llama_server_bin_for(model);
        if !bin.exists() {
            bail!("llama-server binary not found at {}", bin.display());
        }

        let model_path = self.resolve_rel_path(&model.path);
        if !model_path.is_file() {
            bail!("Model file not found at {}", model_path.display());
        }
        let mm_path = if let Some(p) = model.mmproj_path.as_ref() {
            let resolved = self.resolve_rel_path(p);
            if !resolved.is_file() {
                bail!("Multimodal projector file not found at {}", resolved.display());
            }
            Some(resolved.display().to_string())
        } else {
            None
        };

        let (ctx, ngl, nkvo, cpu_only) = if gaming_now || force_cpu_only || fit.cpu_only {
            let model_ctx = model.recommended_ctx.unwrap_or(fit.recommended_ctx);
            (
                fit.recommended_ctx.min(model_ctx),
                fit.recommended_ngl,
                fit.use_nkvo,
                fit.cpu_only,
            )
        } else {
            let model_ctx = model.recommended_ctx.unwrap_or(fit.recommended_ctx);
            let safe_ngl = match (model.gpu_layers, fit.recommended_ngl) {
                (Some(m_ngl), f_ngl) if f_ngl >= 0 => m_ngl.min(f_ngl),
                (Some(m_ngl), _) => m_ngl,
                (None, f_ngl) => f_ngl,
            };
            let safe_nkvo = match model.kv_in_ram {
                Some(explicit) => explicit || fit.use_nkvo,
                None => fit.use_nkvo || model_ctx > self.hardware.prefer_kv_in_ram_above_ctx,
            };
            (
                model_ctx,
                safe_ngl,
                safe_nkvo,
                fit.cpu_only,
            )
        };

        let mut args = self.hardware.build_llama_args(
            &model_path.display().to_string(),
            mm_path.as_deref(),
            ctx,
            ngl,
            nkvo,
            cpu_only,
            model.kv_cache_type.as_deref(),
        );
        if model
            .capabilities
            .as_ref()
            .is_some_and(|caps| caps.iter().any(|cap| cap == "embeddings"))
        {
            args.extend([
                "--embedding".to_string(),
                "--pooling".to_string(),
                "mean".to_string(),
            ]);
        }
        if model.backend.as_deref() == Some("llama_ocr2") {
            args.push("--jinja".to_string());
            args.push("--image-max-tokens".to_string());
            args.push("273".to_string());
        }
        args.extend([
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
        ]);

        let llama_dir = self.llama_lib_dir();
        let model_lib_dir = self.llama_lib_dir_for(model);
        let library_path = if model_lib_dir != llama_dir {
            format!("{}:{}", model_lib_dir.display(), llama_dir.display())
        } else {
            llama_dir.display().to_string()
        };
        let child = Command::new(&bin)
            .args(&args)
            .env("LD_LIBRARY_PATH", library_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("Failed to launch {}", bin.display()))?;

        Ok((
            ManagedChild {
                model_id: model.id.clone(),
                port,
                child,
            },
            ctx,
            ngl,
            nkvo,
            cpu_only,
        ))
    }

    pub fn unload_gpu_model(&self) {
        let mut guard = self.gpu_proc.lock().unwrap();
        if let Some(mut proc) = guard.take() {
            let _ = proc.child.kill();
            let _ = proc.child.wait();
            tracing::info!("Unloaded model '{}'", proc.model_id);
            self.emit_live_event(
                "UNLOAD",
                Some(&proc.model_id),
                format!("Stopped llama-server on port {}", proc.port),
            );
        }
        *self.attached_external_gpu.lock().unwrap() = false;
        *self.gaming_last_used_at.lock().unwrap() = None;
    }

    pub fn unload_to_idle(&self) {
        self.unload_gpu_model();
        *self.active_primary_override.lock().unwrap() = None;
    }

    pub fn shutdown_all(&self) {
        self.unload_to_idle();
    }

    fn collect_known_pids(&self) -> HashSet<u32> {
        let mut own_pids = HashSet::new();
        own_pids.insert(std::process::id());
        if let Some(ref p) = *self.gpu_proc.lock().unwrap() {
            own_pids.insert(p.child.id());
        }
        own_pids
    }

    fn check_gaming_now(&self, need_free_vram: bool) -> GamingStatus {
        let own_pids = self.collect_known_pids();
        let lc = self.manifest.lifecycle.as_ref();
        let vram_trig = lc.and_then(|l| l.gaming_vram_trigger_mib).unwrap_or(500);
        let hints = lc
            .and_then(|l| l.gaming_process_hints.clone())
            .unwrap_or_default();
        check_gaming_and_power_with_vram(&own_pids, vram_trig, &hints, need_free_vram)
    }

    fn reap_dead_gpu_proc(&self) -> Option<String> {
        let mut guard = self.gpu_proc.lock().unwrap();
        if let Some(ref mut proc) = *guard {
            match proc.child.try_wait() {
                Ok(None) => return Some(proc.model_id.clone()),
                Ok(Some(exit_status)) => {
                    let id = proc.model_id.clone();
                    guard.take();
                    *self.gaming_last_used_at.lock().unwrap() = None;
                    *self.active_primary_override.lock().unwrap() = None;
                    tracing::warn!("Reaped exited llama-server for '{id}' ({exit_status})");
                    return None;
                }
                Err(_) => return Some(proc.model_id.clone()),
            }
        }
        None
    }

    fn should_idle_unload_now(&self) -> Option<u64> {
        let has_loaded = self.reap_dead_gpu_proc().is_some();
        let active = self.active_inference_count.load(Ordering::SeqCst);
        let elapsed = self
            .gaming_last_used_at
            .lock()
            .unwrap()
            .map(|t| t.elapsed().as_secs());
        if should_idle_unload(
            has_loaded,
            self.always_load_when_idle,
            self.idle_unload_secs,
            active,
            elapsed,
        ) {
            elapsed
        } else {
            None
        }
    }

    pub fn poll_lifecycle_tick(&self) -> GamingStatus {
        let lc = self.manifest.lifecycle.as_ref();
        let cooldown = lc.and_then(|l| l.gaming_reload_cooldown_secs).unwrap_or(45);
        let min_free = lc
            .and_then(|l| l.min_free_vram_for_reload_mib)
            .unwrap_or(4500);

        let was_gaming = *self.gaming_active.lock().unwrap();
        let status = self.check_gaming_now(was_gaming);
        *self.on_ac_power.lock().unwrap() = status.on_ac_power;

        let busy_or_recent = self.active_inference_count.load(Ordering::SeqCst) > 0
            || self
                .gaming_last_used_at
                .lock()
                .unwrap()
                .is_some_and(|t| t.elapsed() < Duration::from_secs(25));

        let was_active = *self.gaming_active.lock().unwrap();
        if status.active {
            *self.gaming_active.lock().unwrap() = true;
            *self.gaming_reason.lock().unwrap() = status.reason.clone();
            *self.gaming_ended_at.lock().unwrap() = None;
            if !was_active {
                tracing::info!(
                    "Gaming detected ({:?}); unloading idle model",
                    status.reason
                );
                self.emit_live_event(
                    "GAMING",
                    None,
                    status.reason.clone().unwrap_or_else(|| "Gaming active".into()),
                );
            }
            if !busy_or_recent {
                self.unload_to_idle();
            }
        } else if was_active {
            let mut ended = self.gaming_ended_at.lock().unwrap();
            let start = *ended.get_or_insert_with(Instant::now);
            if start.elapsed() >= Duration::from_secs(cooldown)
                && (status.free_vram_mib >= min_free || self.hardware.gpus.is_empty())
            {
                *self.gaming_active.lock().unwrap() = false;
                *self.gaming_reason.lock().unwrap() = None;
                *ended = None;
                if self.always_load_when_idle {
                    tracing::info!("Gaming Mode ended; reloading primary model");
                    let primary = self.primary_model_id();
                    let _ = self.ensure_gpu_model(&primary);
                } else {
                    tracing::info!("Gaming Mode ended; staying unloaded until next request");
                }
            }
        } else if let Some(idle_secs) = self.should_idle_unload_now()
            && let Ok(_gate) = self.operation_gate.try_lock()
            && let Some(confirmed_idle) = self.should_idle_unload_now()
        {
            tracing::info!(
                "Model idle for {}s (limit {}s); unloading to free RAM/VRAM",
                confirmed_idle.max(idle_secs),
                self.idle_unload_secs
            );
            self.emit_live_event(
                "IDLE",
                None,
                format!(
                    "Idle {}s >= {}s; freeing RAM/VRAM",
                    confirmed_idle.max(idle_secs),
                    self.idle_unload_secs
                ),
            );
            self.unload_to_idle();
        }
        status
    }

    pub fn status(&self) -> EngineRuntimeStatus {
        let active_gpu_model = self
            .reap_dead_gpu_proc()
            .or_else(|| {
                (*self.attached_external_gpu.lock().unwrap()
                    || is_local_port_alive(self.primary_port))
                .then(|| format!("{} (external/serve)", self.primary_model_id()))
            });
        let idle_for_secs = if active_gpu_model.is_some()
            && self.active_inference_count.load(Ordering::SeqCst) == 0
        {
            self.gaming_last_used_at
                .lock()
                .unwrap()
                .map(|t| t.elapsed().as_secs())
        } else {
            None
        };
        EngineRuntimeStatus {
            active_gpu_model,
            always_load_when_idle: self.always_load_when_idle,
            idle_unload_secs: self.idle_unload_secs,
            idle_for_secs,
            gaming_mode: *self.gaming_active.lock().unwrap(),
            gaming_reason: self.gaming_reason.lock().unwrap().clone(),
            on_ac_power: *self.on_ac_power.lock().unwrap(),
            warnings: self.warnings.lock().unwrap().clone(),
        }
    }

    pub fn emit_live_event(&self, kind: &str, model: Option<&str>, detail: impl Into<String>) {
        let event = LiveDebugEvent {
            ts: chrono::Local::now().format("%H:%M:%S%.3f").to_string(),
            kind: kind.to_string(),
            model: model.map(str::to_string),
            detail: detail.into(),
        };
        let _ = self.debug_tx.send(event);
    }

    pub fn subscribe_debug(&self) -> broadcast::Receiver<LiveDebugEvent> {
        self.debug_tx.subscribe()
    }

    fn set_live_op(&self, op: Option<String>) {
        *self.live_active_op.lock().unwrap() = op;
    }

    pub fn live_ps_snapshot(&self) -> LivePsSnapshot {
        let status = self.status();
        let gpus = query_live_gpu_telemetry();
        let pid_vram = query_gpu_compute_vram_by_pid();

        let mut sys = self.live_sys.lock().unwrap();
        sys.refresh_memory();
        sys.refresh_cpu_usage();
        sys.refresh_processes(ProcessesToUpdate::All, true);

        let managed_gpu = {
            let guard = self.gpu_proc.lock().unwrap();
            guard.as_ref().map(|p| (p.child.id(), p.model_id.clone(), p.port))
        };

        let self_pid = std::process::id();
        let cpu_count = sys.cpus().len();
        let mut processes = Vec::new();
        for (pid, proc_info) in sys.processes() {
            if proc_info.thread_kind().is_some() {
                continue;
            }
            let raw_pid = pid.as_u32();
            let pname = proc_info.name().to_string_lossy().to_string();
            let is_managed = managed_gpu.as_ref().is_some_and(|(mpid, _, _)| *mpid == raw_pid);
            let is_engine_proc = raw_pid == self_pid
                || is_managed
                || pname.contains("llama-server")
                || pname.contains("sd-cli");
            if !is_engine_proc {
                continue;
            }
            let (role, model_id, port) = if raw_pid == self_pid {
                ("daemon".to_string(), None, None)
            } else if let Some((_, mid, mport)) = managed_gpu.as_ref().filter(|(mpid, _, _)| *mpid == raw_pid) {
                ("model-server".to_string(), Some(mid.clone()), Some(*mport))
            } else if pname.contains("sd-cli") {
                ("image-gen".to_string(), None, None)
            } else {
                ("llama-ephemeral".to_string(), None, None)
            };
            processes.push(LiveProcessEntry {
                pid: raw_pid,
                name: pname,
                role,
                model_id,
                port,
                rss_mib: proc_info.memory() / (1024 * 1024),
                vram_mib: pid_vram.get(&raw_pid).copied().unwrap_or(0),
                cpu_pct: normalize_process_cpu_pct(proc_info.cpu_usage(), cpu_count),
            });
        }
        processes.sort_by_key(|p| if p.role == "daemon" { 0 } else { 1 });

        let host_cpu_pct = if sys.cpus().is_empty() {
            0.0
        } else {
            sys.cpus().iter().map(|c| c.cpu_usage()).sum::<f32>() / sys.cpus().len() as f32
        };

        LivePsSnapshot {
            ts: chrono::Local::now().format("%H:%M:%S").to_string(),
            primary_model: self.primary_model_id(),
            configured_primary: self.configured_primary_model_id(),
            active_model: status.active_gpu_model,
            active_op: self.live_active_op.lock().unwrap().clone(),
            active_requests: self.active_inference_count.load(Ordering::SeqCst),
            always_load_when_idle: status.always_load_when_idle,
            idle_unload_secs: status.idle_unload_secs,
            idle_for_secs: status.idle_for_secs,
            gaming_mode: status.gaming_mode,
            gaming_reason: status.gaming_reason,
            host_cpu_pct,
            host_ram_used_mib: sys.used_memory() / (1024 * 1024),
            host_ram_total_mib: sys.total_memory() / (1024 * 1024),
            gpus,
            processes,
        }
    }

    pub async fn wait_server_ready(&self, port: u16, timeout_secs: u64) -> Result<()> {
        let url = format!("http://127.0.0.1:{port}/health");
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        while Instant::now() < deadline {
            if port == self.primary_port {
                let mut guard = self.gpu_proc.lock().unwrap();
                if let Some(ref mut proc) = *guard
                    && let Ok(Some(status)) = proc.child.try_wait()
                {
                    let id = proc.model_id.clone();
                    guard.take();
                    bail!("llama-server for '{id}' exited during startup ({status})");
                }
            }
            if let Ok(resp) = self.http.get(&url).send().await
                && resp.status().is_success()
            {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(60)).await;
        }
        bail!("Timed out waiting for llama-server on port {port}");
    }

    async fn chat_completion_raw(
        &self,
        model_id: Option<&str>,
        messages: Vec<Value>,
        temperature: f32,
        max_tokens: u32,
    ) -> Result<Value> {
        self.active_inference_count.fetch_add(1, Ordering::SeqCst);
        let _guard = InferenceGuard(self);

        let chosen = model_id
            .map(|s| s.to_string())
            .unwrap_or_else(|| self.primary_model_id());
        let started = Instant::now();
        self.set_live_op(Some(format!("api:chat -> {chosen}")));
        self.emit_live_event("REQ", Some(&chosen), format!("api/chat max_tokens={max_tokens}"));

        // If background `aieco serve` owns primary_port and caller asked for a specialist model
        // (e.g. `qwen3_vl_8b_thinking` or `qwen3_14b_heavy`), run ephemerally on primary_port + 10.
        if chosen != self.primary_model_id()
            && !self.single_model_mode
            && self.gpu_proc.lock().unwrap().is_none()
            && is_local_port_alive(self.primary_port)
        {
            return self
                .run_ephemeral_chat_completion(&chosen, messages, temperature, max_tokens)
                .await;
        }

        self.ensure_gpu_model(&chosen)?;
        if let Err(first_err) = self.wait_server_ready(self.primary_port, 60).await {
            tracing::warn!(
                "GPU model '{chosen}' startup failed ({first_err}); retrying CPU/RAM offload (-dev none -ngl 0)"
            );
            self.ensure_gpu_model_with_offload(&chosen, true)?;
            self.wait_server_ready(self.primary_port, 90).await?;
        }

        match self
            .post_chat_completions(
                self.primary_port,
                &chosen,
                messages.clone(),
                temperature,
                max_tokens,
            )
            .await
        {
            Ok(v) => {
                let comp = v
                    .pointer("/usage/completion_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                self.emit_live_event(
                    "DONE",
                    Some(&chosen),
                    format!("api/chat {}ms tokens={comp}", started.elapsed().as_millis()),
                );
                self.set_live_op(None);
                Ok(v)
            }
            Err(post_err) => {
                tracing::warn!(
                    "Inference request on '{chosen}' failed ({post_err}); recovering with CPU/RAM offload or primary fallback"
                );
                if self.ensure_gpu_model_with_offload(&chosen, true).is_ok()
                    && self.wait_server_ready(self.primary_port, 90).await.is_ok()
                    && let Ok(v) = self
                        .post_chat_completions(
                            self.primary_port,
                            &chosen,
                            messages.clone(),
                            temperature,
                            max_tokens,
                        )
                        .await
                {
                    return Ok(v);
                }
                let primary = self.primary_model_id();
                if chosen != primary {
                    self.ensure_gpu_model(&primary)?;
                    self.wait_server_ready(self.primary_port, 60).await?;
                    return self
                        .post_chat_completions(
                            self.primary_port,
                            &primary,
                            messages,
                            temperature,
                            max_tokens,
                        )
                        .await;
                }
                Err(post_err)
            }
        }
    }

    async fn spawn_ephemeral_server(&self, model_id: &str) -> Result<(u16, EphemeralServerHandle)> {
        let model = self
            .find_available_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?
            .clone();
        let ephemeral_port = self.primary_port + 10;
        let live_free = current_free_vram_mib().or(Some(0));
        let (mc, _ctx, _ngl, _nkvo, _cpu_only) =
            self.spawn_llama_on_port(&model, ephemeral_port, true, live_free, false)?;
        let mut handle = EphemeralServerHandle(Some(mc));
        if let Err(first_err) = self.wait_server_ready(ephemeral_port, 90).await {
            tracing::warn!(
                "Ephemeral GPU/hybrid consult failed ({first_err}); retrying CPU/RAM offload"
            );
            drop(handle);
            let (mc2, ..) =
                self.spawn_llama_on_port(&model, ephemeral_port, true, live_free, true)?;
            handle = EphemeralServerHandle(Some(mc2));
            self.wait_server_ready(ephemeral_port, 120).await?;
        }
        Ok((ephemeral_port, handle))
    }

    async fn run_ephemeral_chat_completion(
        &self,
        model_id: &str,
        messages: Vec<Value>,
        temperature: f32,
        max_tokens: u32,
    ) -> Result<Value> {
        let (ephemeral_port, handle) = self.spawn_ephemeral_server(model_id).await?;
        let started = Instant::now();
        self.emit_live_event(
            "EPHEMERAL",
            Some(model_id),
            format!("Consult on port {ephemeral_port}"),
        );
        let res = self
            .post_chat_completions(ephemeral_port, model_id, messages, temperature, max_tokens)
            .await;
        self.emit_live_event(
            "DONE",
            Some(model_id),
            format!("ephemeral {}ms", started.elapsed().as_millis()),
        );
        drop(handle);
        res
    }

    async fn post_chat_completions(
        &self,
        port: u16,
        model_id: &str,
        messages: Vec<Value>,
        temperature: f32,
        max_tokens: u32,
    ) -> Result<Value> {
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let model = self.find_model(model_id);
        let is_ocr = model.is_some_and(|m| m.backend.as_deref() == Some("llama_ocr2"));
        let is_thinking = model.is_some_and(ManifestModel::is_thinking_model);
        let (top_p, min_p, repeat_penalty, presence_penalty, frequency_penalty) = if is_ocr {
            (1.0, 0.0, 1.0, 0.0, 0.0)
        } else if is_thinking {
            // Preserve natural chain-of-thought sampling for thinking/reasoning models.
            (0.95, 0.0, 1.05, 0.0, 0.0)
        } else {
            (0.88, 0.06, 1.24, 0.55, 0.45)
        };
        let payload = json!({
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "repeat_last_n": 128,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
        });
        let resp = self.http.post(&url).json(&payload).send().await?;
        let status = resp.status();
        let body: Value = resp.json().await?;
        if !status.is_success() {
            bail!("Inference error ({status}): {body}");
        }
        Ok(body)
    }

    async fn ensure_model_ready_on_port(
        &self,
        model_id: &str,
    ) -> Result<(u16, Option<EphemeralServerHandle>)> {
        if model_id != self.primary_model_id()
            && !self.single_model_mode
            && self.gpu_proc.lock().unwrap().is_none()
            && is_local_port_alive(self.primary_port)
        {
            let (ephemeral_port, handle) = self.spawn_ephemeral_server(model_id).await?;
            return Ok((ephemeral_port, Some(handle)));
        }

        self.ensure_gpu_model(model_id)?;
        if let Err(first_err) = self.wait_server_ready(self.primary_port, 60).await {
            tracing::warn!(
                "GPU model '{model_id}' startup failed ({first_err}); retrying CPU/RAM offload (-dev none -ngl 0)"
            );
            self.ensure_gpu_model_with_offload(model_id, true)?;
            self.wait_server_ready(self.primary_port, 90).await?;
        }
        Ok((self.primary_port, None))
    }

    /// Serves an OpenAI `/v1/chat/completions` request (streaming or JSON) while holding
    /// the serialized operation gate, active inference guard, and any ephemeral child handle.
    pub async fn openai_chat_completions(
        self: &Arc<Self>,
        model_id: &str,
        mut payload: Value,
    ) -> Result<OpenAiChatResponse> {
        let suppress_thinking = payload
            .as_object_mut()
            .and_then(|obj| obj.remove("_aieco_suppress_thinking"))
            .and_then(|v| v.as_bool())
            .unwrap_or(self.disable_thinking);
        let gate = Arc::clone(&self.operation_gate).lock_owned().await;
        let inference = OwnedInferenceGuard::new(Arc::clone(self));
        let (port, ephemeral) = self.ensure_model_ready_on_port(model_id).await?;
        let is_stream = payload
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let started = Instant::now();
        self.set_live_op(Some(format!(
            "v1/{} -> {model_id}",
            if is_stream { "stream" } else { "chat" }
        )));
        self.emit_live_event(
            "REQ",
            Some(model_id),
            format!(
                "/v1/chat/completions stream={is_stream} port={port}"
            ),
        );
        payload["model"] = json!(model_id);
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");

        let resp = match self.http.post(&url).json(&payload).send().await {
            Ok(resp) if resp.status().is_success() => resp,
            Ok(resp) if ephemeral.is_none() && resp.status().is_server_error() => {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                tracing::warn!(
                    "OpenAI inference on '{model_id}' returned {status} ({body}); retrying CPU/RAM offload"
                );
                self.ensure_gpu_model_with_offload(model_id, true)?;
                self.wait_server_ready(self.primary_port, 90).await?;
                self.http.post(&url).json(&payload).send().await?
            }
            Ok(resp) if resp.status().is_client_error() => {
                let status = resp.status().as_u16();
                let raw = resp.text().await.unwrap_or_default();
                return Ok(OpenAiChatResponse::UpstreamError {
                    status,
                    body: normalize_llama_error_body(&raw),
                });
            }
            Ok(resp) => {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                bail!("Inference error ({status}): {body}");
            }
            Err(err) if ephemeral.is_none() => {
                tracing::warn!(
                    "OpenAI inference request on '{model_id}' failed ({err}); retrying CPU/RAM offload"
                );
                self.ensure_gpu_model_with_offload(model_id, true)?;
                self.wait_server_ready(self.primary_port, 90).await?;
                self.http.post(&url).json(&payload).send().await?
            }
            Err(err) => return Err(err.into()),
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("Inference error ({status}): {body}");
        }

        let lease = OwnedChatLease {
            _gate: gate,
            _inference: inference,
            _ephemeral: ephemeral,
        };
        if is_stream {
            self.emit_live_event("STREAM", Some(model_id), "SSE stream active");
            self.set_live_op(None);
            Ok(OpenAiChatResponse::Stream {
                response: resp,
                lease,
            })
        } else {
            let mut body: Value = resp.json().await?;
            body["model"] = json!(model_id);
            clean_openai_chat_response(&mut body, suppress_thinking);
            let comp = body
                .pointer("/usage/completion_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            self.emit_live_event(
                "DONE",
                Some(model_id),
                format!("/v1/chat {}ms tokens={comp}", started.elapsed().as_millis()),
            );
            self.set_live_op(None);
            Ok(OpenAiChatResponse::Json(body))
        }
    }

    async fn post_embeddings(&self, port: u16, inputs: &[String]) -> Result<Value> {
        let url = format!("http://127.0.0.1:{port}/v1/embeddings");
        let resp = self
            .http
            .post(&url)
            .json(&json!({"input": inputs}))
            .send()
            .await?;
        let status = resp.status();
        let body: Value = resp.json().await?;
        if !status.is_success() {
            bail!("Embedding error ({status}): {body}");
        }
        Ok(body)
    }

    async fn embed_raw(&self, model_id: &str, inputs: &[String]) -> Result<Value> {
        let _operation = self.operation_gate.lock().await;
        self.active_inference_count.fetch_add(1, Ordering::SeqCst);
        let _guard = InferenceGuard(self);
        let model = self
            .find_available_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?;
        if model.backend.as_deref().unwrap_or("llama") != "llama"
            || !model.supports("embeddings")
        {
            bail!("Model '{model_id}' is not configured for embeddings");
        }

        let started = Instant::now();
        self.set_live_op(Some(format!("embed -> {model_id}")));
        self.emit_live_event("EMBED", Some(model_id), format!("{} input(s)", inputs.len()));
        self.ensure_gpu_model(model_id)?;
        if let Err(first_err) = self.wait_server_ready(self.primary_port, 60).await {
            tracing::warn!("Embedding model startup failed ({first_err}); retrying on CPU/RAM");
            self.ensure_gpu_model_with_offload(model_id, true)?;
            self.wait_server_ready(self.primary_port, 90).await?;
        }
        let res = match self.post_embeddings(self.primary_port, inputs).await {
            Ok(body) => Ok(body),
            Err(first_err) => {
                tracing::warn!("Embedding request failed ({first_err}); retrying on CPU/RAM");
                self.ensure_gpu_model_with_offload(model_id, true)?;
                self.wait_server_ready(self.primary_port, 90).await?;
                self.post_embeddings(self.primary_port, inputs).await
            }
        };
        self.emit_live_event(
            "DONE",
            Some(model_id),
            format!("embed {}ms", started.elapsed().as_millis()),
        );
        self.set_live_op(None);
        res
    }

    pub async fn openai_embeddings(&self, model_id: &str, inputs: &[String]) -> Result<Value> {
        let mut body = self.embed_raw(model_id, inputs).await?;
        body["model"] = json!(model_id);
        Ok(body)
    }

    pub async fn embed_texts(&self, model_id: &str, inputs: &[String]) -> Result<Value> {
        let body = self.embed_raw(model_id, inputs).await?;
        let vectors = body
            .get("data")
            .and_then(Value::as_array)
            .context("Embedding server returned no data array")?
            .iter()
            .map(|item| {
                item.get("embedding")
                    .and_then(Value::as_array)
                    .context("Embedding server returned an invalid vector")?
                    .iter()
                    .map(|n| {
                        n.as_f64()
                            .map(|v| v as f32)
                            .context("Embedding vector contains a non-number")
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let dimensions = vectors.first().map_or(0, Vec::len);
        Ok(json!({"model": model_id, "dimensions": dimensions, "embeddings": vectors}))
    }

    pub async fn generate_image(
        &self,
        model_id: &str,
        prompt: &str,
        enhance_prompt: bool,
        width: u32,
        height: u32,
        output_dir: &Path,
    ) -> Result<ImageGenerationResult> {
        let _operation = self.operation_gate.lock().await;
        self.active_inference_count.fetch_add(1, Ordering::SeqCst);
        let _guard = InferenceGuard(self);
        self.set_live_op(Some(format!("image_gen ({width}x{height}) -> {model_id}")));
        self.emit_live_event("IMAGE", Some(model_id), format!("sd-cli {width}x{height}"));
        let model = self
            .find_available_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?
            .clone();
        if model.backend.as_deref() != Some("stable_diffusion") {
            bail!("Model '{model_id}' is not configured for image generation");
        }
        let encoder_id = model
            .encoder_model_id
            .as_deref()
            .context("Image model has no text encoder configured")?;
        let encoder = self
            .find_model(encoder_id)
            .with_context(|| self.explain_unavailable_model(encoder_id))?;
        let mut final_prompt = prompt.trim().to_string();
        let mut model_chain = Vec::new();
        if enhance_prompt {
            if let Some(prompt_model_id) = model.prompt_model_id.as_deref() {
                if let Some(prompt_model) = self.find_available_model(prompt_model_id) {
                    if prompt_model.supports("chat") {
                        tracing::info!(
                            "Chaining image request through prompt model '{prompt_model_id}' then '{model_id}'"
                        );
                        let planning_messages = vec![
                            json!({
                                "role":"system",
                                "content":"Turn the user's image idea into one concise, vivid image-generation prompt for FLUX. Preserve the requested subject, action, setting, and style. Add useful composition, lighting, color, and detail. Return only the prompt, with no explanation, preamble, markdown, or analysis. Do not add text or lettering unless requested."
                            }),
                            json!({"role":"user", "content":prompt}),
                        ];
                        match self
                            .chat_completion_raw(Some(prompt_model_id), planning_messages, 0.5, 384)
                            .await
                        {
                            Ok(response) => {
                                if let Some(refined) = response
                                    .pointer("/choices/0/message/content")
                                    .and_then(Value::as_str)
                                    .map(str::trim)
                                    .filter(|text| !text.is_empty())
                                {
                                    final_prompt = refined.to_string();
                                    model_chain.push(prompt_model_id.to_string());
                                } else {
                                    tracing::warn!(
                                        "Prompt model '{prompt_model_id}' returned an empty prompt; using the original request"
                                    );
                                }
                            }
                            Err(error) => {
                                tracing::warn!(
                                    "Prompt model '{prompt_model_id}' failed ({error}); using the original request"
                                );
                            }
                        }
                    } else {
                        tracing::warn!(
                            "Configured prompt model '{prompt_model_id}' has no chat capability; using the original request"
                        );
                    }
                } else {
                    tracing::warn!(
                        "{}; using the original image prompt directly",
                        self.explain_unavailable_model(prompt_model_id)
                    );
                }
            }
        }
        model_chain.push(model_id.to_string());
        let model_path = self.resolve_rel_path(&model.path);
        let encoder_path = self.resolve_rel_path(&encoder.path);
        let vae_path = self.resolve_rel_path(
            model
                .vae_path
                .as_deref()
                .context("Image model has no VAE configured")?,
        );
        for required in [&model_path, &encoder_path, &vae_path] {
            if !required.is_file() {
                bail!("Image generation asset is missing: {}", required.display());
            }
        }
        let bin = self.stable_diffusion_cli_bin();
        if !bin.is_file() {
            bail!("stable-diffusion.cpp CLI not found at {}", bin.display());
        }
        std::fs::create_dir_all(output_dir)?;
        static IMAGE_SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        let sequence = IMAGE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let output_path = output_dir.join(format!(
            "aieco-image-{}-{sequence}.png",
            chrono::Utc::now().format("%Y%m%dT%H%M%S%.3fZ")
        ));
        let prompt = final_prompt;
        let bin_dir = bin.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        let model_path_string = model_path.display().to_string();
        let encoder_path_string = encoder_path.display().to_string();
        let vae_path_string = vae_path.display().to_string();
        let output_path_string = output_path.display().to_string();
        let threads = self.hardware.optimal_threads.max(1).to_string();
        let external_primary =
            self.gpu_proc.lock().unwrap().is_none() && is_local_port_alive(self.primary_port);

        self.unload_gpu_model();
        let command_result = tokio::task::spawn_blocking(move || {
            let mut command = Command::new(&bin);
            command
                .arg("--diffusion-model")
                .arg(&model_path_string)
                .arg("--llm")
                .arg(&encoder_path_string)
                .arg("--vae")
                .arg(&vae_path_string)
                .arg("--prompt")
                .arg(&prompt)
                .arg("--steps")
                .arg("16")
                .arg("--cfg-scale")
                .arg("1.0")
                .arg("--sampling-method")
                .arg("euler")
                .arg("--width")
                .arg(width.to_string())
                .arg("--height")
                .arg(height.to_string())
                .arg("--threads")
                .arg(threads);
            if external_primary {
                command.arg("--backend").arg("cpu");
            } else {
                command.arg("--offload-to-cpu").arg("--max-vram").arg("5");
            }
            let output = command
                .arg("--output")
                .arg(&output_path_string)
                .env("LD_LIBRARY_PATH", bin_dir)
                .output()
                .context("Failed to start stable-diffusion.cpp")?;
            if !output.status.success() {
                if let Ok(image) = std::fs::read(&output_path_string)
                    && image::load_from_memory(&image).is_ok()
                {
                    tracing::warn!(
                        "stable-diffusion.cpp exited with {} during cleanup after writing {}",
                        output.status,
                        output_path_string
                    );
                    return Ok::<_, anyhow::Error>(image);
                }
                let stderr = String::from_utf8_lossy(&output.stderr);
                let stdout = String::from_utf8_lossy(&output.stdout);
                bail!(
                    "Image generation failed: {}",
                    truncate(&format!("{stderr}\n{stdout}"), 4000)
                );
            }
            let image = std::fs::read(&output_path_string).with_context(|| {
                format!("Image runtime produced no file at {output_path_string}")
            })?;
            Ok::<_, anyhow::Error>(image)
        })
        .await
        .context("Image generation task failed")?;
        let restore = if self.always_load_when_idle && !*self.gaming_active.lock().unwrap() {
            self.ensure_gpu_model(&self.primary_model_id())
        } else {
            Ok(())
        };
        self.emit_live_event(
            "DONE",
            Some(&model.id),
            format!("image saved {}", output_path.display()),
        );
        self.set_live_op(None);
        if let Err(error) = restore {
            tracing::warn!("Could not restore primary model after image generation: {error}");
        }
        Ok(ImageGenerationResult {
            output_path,
            bytes: command_result?,
            model_chain,
        })
    }

    pub async fn upscale_image(
        &self,
        model_id: &str,
        image_base64: &str,
        target_8k: bool,
        repeats: u32,
        tile_size: u32,
        output_dir: &Path,
    ) -> Result<ImageUpscaleResult> {
        let _operation = self.operation_gate.lock().await;
        self.active_inference_count.fetch_add(1, Ordering::SeqCst);
        let _guard = InferenceGuard(self);
        let started = Instant::now();
        let repeats = repeats.clamp(1, 2);
        let tile_size = tile_size.clamp(64, 512);
        self.set_live_op(Some(format!("upscale -> {model_id}")));
        self.emit_live_event(
            "UPSCALE",
            Some(model_id),
            format!("sd-cli repeats={repeats} tile={tile_size} target_8k={target_8k}"),
        );

        let model = self
            .find_available_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?
            .clone();
        if model.backend.as_deref() != Some("stable_diffusion") || !model.supports("upscale") {
            bail!("Model '{model_id}' is not configured for image upscaling");
        }
        let model_path = self.resolve_rel_path(&model.path);
        if !model_path.is_file() {
            bail!("Upscale model is missing: {}", model_path.display());
        }
        let bin = self.stable_diffusion_cli_bin();
        if !bin.is_file() {
            bail!("stable-diffusion.cpp CLI not found at {}", bin.display());
        }

        let raw_bytes = base64::engine::general_purpose::STANDARD
            .decode(image_base64)
            .context("Failed to decode base64 input image")?;
        let decoded =
            image::load_from_memory(&raw_bytes).context("Failed to decode input image")?;
        let (input_width, input_height) = (decoded.width(), decoded.height());

        std::fs::create_dir_all(output_dir)?;
        static UPSCALE_SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        let sequence = UPSCALE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%S%.3fZ").to_string();
        let temp_input_path = output_dir.join(format!(".tmp-upscale-in-{stamp}-{sequence}.png"));
        let output_path = output_dir.join(format!("aieco-upscale-{stamp}-{sequence}.png"));

        // Prepare input image: if 8K is requested on an image smaller than 1920px on the longest
        // edge, pre-scale to 1920px so a single 4x ESRGAN pass lands cleanly at 7680px (8K).
        let prepared = if target_8k && input_width.max(input_height) < 1920 && repeats == 1 {
            let max_edge = input_width.max(input_height).max(1) as f64;
            let scale = 1920.0 / max_edge;
            let pre_w = ((input_width as f64 * scale).round() as u32).max(1);
            let pre_h = ((input_height as f64 * scale).round() as u32).max(1);
            decoded.resize_exact(pre_w, pre_h, image::imageops::FilterType::Lanczos3)
        } else {
            decoded
        };
        prepared
            .save_with_format(&temp_input_path, image::ImageFormat::Png)
            .context("Failed to write temporary upscale input PNG")?;

        let bin_dir = bin.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        let model_path_string = model_path.display().to_string();
        let input_path_string = temp_input_path.display().to_string();
        let output_path_string = output_path.display().to_string();
        let threads = self.hardware.optimal_threads.max(1).to_string();
        let external_primary =
            self.gpu_proc.lock().unwrap().is_none() && is_local_port_alive(self.primary_port);

        self.unload_gpu_model();
        let command_result = tokio::task::spawn_blocking(move || {
            let mut command = Command::new(&bin);
            command
                .arg("-M")
                .arg("upscale")
                .arg("--upscale-model")
                .arg(&model_path_string)
                .arg("-i")
                .arg(&input_path_string)
                .arg("-o")
                .arg(&output_path_string)
                .arg("--upscale-repeats")
                .arg(repeats.to_string())
                .arg("--upscale-tile-size")
                .arg(tile_size.to_string())
                .arg("--threads")
                .arg(threads);
            if external_primary {
                command.arg("--backend").arg("cpu");
            }
            let output = command
                .env("LD_LIBRARY_PATH", bin_dir)
                .output()
                .context("Failed to start stable-diffusion.cpp")?;
            let _ = std::fs::remove_file(&input_path_string);
            if !output.status.success() {
                if let Ok(image) = std::fs::read(&output_path_string)
                    && image::image_dimensions(&output_path_string).is_ok()
                {
                    tracing::warn!(
                        "stable-diffusion.cpp exited with {} during cleanup after writing {}",
                        output.status,
                        output_path_string
                    );
                    return Ok::<_, anyhow::Error>(image);
                }
                let stderr = String::from_utf8_lossy(&output.stderr);
                let stdout = String::from_utf8_lossy(&output.stdout);
                bail!(
                    "Image upscale failed: {}",
                    truncate(&format!("{stderr}\n{stdout}"), 4000)
                );
            }
            let image = std::fs::read(&output_path_string).with_context(|| {
                format!("Upscale runtime produced no file at {output_path_string}")
            })?;
            Ok::<_, anyhow::Error>(image)
        })
        .await
        .context("Image upscale task failed")?;
        let bytes = command_result?;
        let (output_width, output_height) =
            image::image_dimensions(&output_path).unwrap_or((0, 0));

        let restore = if self.always_load_when_idle && !*self.gaming_active.lock().unwrap() {
            self.ensure_gpu_model(&self.primary_model_id())
        } else {
            Ok(())
        };
        self.emit_live_event(
            "DONE",
            Some(&model.id),
            format!(
                "upscaled {input_width}x{input_height} -> {output_width}x{output_height} in {}ms",
                started.elapsed().as_millis()
            ),
        );
        self.set_live_op(None);
        if let Err(error) = restore {
            tracing::warn!("Could not restore primary model after image upscale: {error}");
        }
        Ok(ImageUpscaleResult {
            output_path,
            bytes,
            input_width,
            input_height,
            output_width,
            output_height,
        })
    }

    pub async fn run_onnx_task(
        &self,
        model_id: &str,
        task: &str,
        _image_mime: &str,
        image_base64: &str,
        point: Option<(f32, f32)>,
    ) -> Result<Value> {
        let _operation = self.operation_gate.lock().await;
        self.active_inference_count.fetch_add(1, Ordering::SeqCst);
        let _guard = InferenceGuard(self);
        let started = Instant::now();
        self.set_live_op(Some(format!("onnx:{task} -> {model_id}")));
        self.emit_live_event("ONNX", Some(model_id), format!("task={task}"));
        let model = self
            .find_available_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?;
        if model.backend.as_deref() != Some("onnx") {
            bail!("Model '{model_id}' is not configured for ONNX inference");
        }
        let model_path = self.resolve_rel_path(&model.path);
        let runtime_library = self.onnxruntime_library();
        if !model_path.is_file() {
            bail!("ONNX model is missing: {}", model_path.display());
        }
        if !runtime_library.is_file() {
            bail!(
                "Native ONNX Runtime is missing: {}. Run 'make onnx-runtime' to prepare it.",
                runtime_library.display()
            );
        }
        let model_path = model_path.clone();
        let runtime_library = runtime_library.clone();
        let model_id = model_id.to_string();
        let task = task.to_string();
        let image_base64 = image_base64.to_string();
        let threads = self.hardware.optimal_threads.max(1);
        let result = tokio::task::spawn_blocking(move || {
            crate::onnx::run(
                &model_path,
                &runtime_library,
                &model_id,
                &task,
                &image_base64,
                point,
                threads,
            )
        })
        .await
        .context("ONNX inference task failed")??;
        self.emit_live_event("DONE", None, format!("onnx {}ms", started.elapsed().as_millis()));
        self.set_live_op(None);
        Ok(result)
    }
}

pub const CONCISE_DIRECT_RULE: &str =
    "Answer directly and concisely. Never repeat, quote, or paraphrase the user prompt or system instructions.";

/// Applies concise system guidance and empty `<think></think>` assistant prefill when
/// thinking suppression is enabled for a thinking-capable model.
pub fn apply_concise_and_thinking_controls(
    messages: &mut Vec<Value>,
    is_thinking_model: bool,
    suppress_thinking: bool,
    concise: bool,
) {
    if concise {
        let already_present = messages.iter().any(|m| {
            m.get("role").and_then(Value::as_str) == Some("system")
                && m.get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|c| c.contains("Never repeat, quote, or paraphrase"))
        });
        if !already_present {
            if let Some(sys_msg) = messages
                .iter_mut()
                .find(|m| m.get("role").and_then(Value::as_str) == Some("system"))
                && let Some(existing) = sys_msg.get("content").and_then(Value::as_str)
            {
                let trimmed = existing.trim();
                let updated = if trimmed.is_empty() {
                    CONCISE_DIRECT_RULE.to_string()
                } else {
                    format!("{trimmed}\n\n{CONCISE_DIRECT_RULE}")
                };
                sys_msg["content"] = json!(updated);
            } else {
                messages.insert(0, json!({"role": "system", "content": CONCISE_DIRECT_RULE}));
            }
        }
    }
    if suppress_thinking && is_thinking_model {
        let last_is_assistant = messages
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("assistant");
        if !last_is_assistant {
            messages.push(json!({"role": "assistant", "content": "<think>\n</think>\n\n"}));
        }
    }
}

/// Strips empty `<think></think>` wrappers unconditionally, and completed `<think>...</think>`
/// blocks when `strip_nonempty_think` is true (leaving unclosed `<think>` untouched).
fn strip_think_prefix(text: &str, strip_nonempty_think: bool) -> String {
    let trimmed = text.trim();
    if let Some(after_open) = trimmed.strip_prefix("<think>")
        && let Some((inner, rest)) = after_open.split_once("</think>")
    {
        let rest_trimmed = rest.trim();
        if (inner.trim().is_empty() || strip_nonempty_think) && !rest_trimmed.is_empty() {
            return rest_trimmed.to_string();
        }
    }
    trimmed.to_string()
}

fn clean_openai_chat_response(body: &mut Value, suppress_thinking: bool) {
    let Some(msg) = body
        .pointer_mut("/choices/0/message")
        .and_then(Value::as_object_mut)
    else {
        return;
    };
    if let Some(content) = msg.get("content").and_then(Value::as_str) {
        let cleaned = strip_think_prefix(content, suppress_thinking);
        msg.insert("content".to_string(), json!(cleaned));
    }
    if suppress_thinking {
        msg.remove("reasoning_content");
    }
}

/// Extracts final assistant text from an OpenAI chat completion response: strips completed
/// inline `<think>...</think>` blocks and falls back to `reasoning_content` if `content` is empty.
#[cfg(test)]
fn extract_chat_completion_text(body: &Value) -> String {
    let content = body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if !content.is_empty() {
        return strip_think_prefix(content, true);
    }
    let reasoning = body
        .pointer("/choices/0/message/reasoning_content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if reasoning.is_empty() {
        return String::new();
    }
    if body
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        == Some("length")
    {
        return format!("[Incomplete reasoning — increase max_tokens]\n{reasoning}");
    }
    reasoning.to_string()
}

pub fn should_idle_unload(
    has_loaded_model: bool,
    always_load_when_idle: bool,
    idle_unload_secs: u64,
    active_inference_count: usize,
    elapsed_since_last_use_secs: Option<u64>,
) -> bool {
    has_loaded_model
        && !always_load_when_idle
        && idle_unload_secs > 0
        && active_inference_count == 0
        && elapsed_since_last_use_secs.is_some_and(|elapsed| elapsed >= idle_unload_secs)
}

pub fn is_local_port_alive(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(50)).is_ok()
}

impl Drop for ModelSupervisor {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

fn normalize_llama_error_body(raw: &str) -> Value {
    if let Ok(mut parsed) = serde_json::from_str::<Value>(raw) {
        if parsed.pointer("/error/type").and_then(Value::as_str)
            == Some("exceed_context_size_error")
            && let Some(err_obj) = parsed.get_mut("error").and_then(Value::as_object_mut)
        {
            err_obj.insert("code".to_string(), json!("context_length_exceeded"));
        }
        if parsed.get("error").is_some() {
            return parsed;
        }
    }
    json!({
        "error": {
            "message": raw,
            "type": "invalid_request_error",
        }
    })
}

fn resolve_under_root(root_dir: &Path, rel: &str) -> PathBuf {
    let p = PathBuf::from(rel);
    if p.is_absolute() {
        p
    } else {
        root_dir.join(p)
    }
}

fn file_size_mib(path: &Path) -> f64 {
    std::fs::metadata(path)
        .map(|meta| meta.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0)
}

fn effective_model_sizes(root_dir: &Path, model: &ManifestModel) -> (f64, f64) {
    let size_mib = if model.size_mib > 0.0 {
        model.size_mib
    } else {
        file_size_mib(&resolve_under_root(root_dir, &model.path))
    };
    let mmproj_mib = match (model.mmproj_size_mib, model.mmproj_path.as_deref()) {
        (Some(sz), _) if sz > 0.0 => sz,
        (_, Some(path)) => file_size_mib(&resolve_under_root(root_dir, path)),
        _ => 0.0,
    };
    (size_mib, mmproj_mib)
}

fn truncate(value: &str, max_chars: usize) -> String {
    let mut chars = value.chars();
    let prefix = chars.by_ref().take(max_chars).collect::<String>();
    if chars.next().is_some() {
        format!("{prefix}…")
    } else {
        prefix
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::hardware::{AllocationMode, HardwareProfile};
    use std::sync::atomic::AtomicUsize;

    static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    pub struct TempRoot {
        pub path: PathBuf,
    }

    impl TempRoot {
        pub fn new(prefix: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "aieco-{prefix}-{}-{seq}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        pub fn touch(&self, rel: &str) {
            let full = self.path.join(rel);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(full, b"stub").unwrap();
        }

        pub fn write(&self, rel: &str, content: &str) {
            let full = self.path.join(rel);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(full, content).unwrap();
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    pub fn dummy_hardware() -> HardwareProfile {
        HardwareProfile {
            probed_at: "2026-01-01T00:00:00Z".to_string(),
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            cpu_brand: "Test CPU".to_string(),
            physical_cores: 4,
            logical_threads: 8,
            optimal_threads: 4,
            ram_total_mib: 32768,
            ram_available_mib: 16384,
            memlock_limit_kib: None,
            load_mode: "none".to_string(),
            gpus: Vec::new(),
            total_vram_mib: 0,
            allocation_mode: AllocationMode::CpuOnly,
            max_concurrent_gpu_models: 0,
            tensor_split: None,
            prefer_kv_in_ram_above_ctx: 0,
        }
    }
}

/// Normalizes `sysinfo::Process::cpu_usage()` (0..100*N) onto the 0..100 host CPU scale.
fn normalize_process_cpu_pct(raw_cpu_pct: f32, logical_cpus: usize) -> f32 {
    if !raw_cpu_pct.is_finite() || raw_cpu_pct <= 0.0 {
        return 0.0;
    }
    let cpus = logical_cpus.max(1) as f32;
    (raw_cpu_pct / cpus).clamp(0.0, 100.0)
}

#[cfg(test)]
mod tests {
    use super::test_support::{TempRoot, dummy_hardware};
    use super::*;
    use crate::config::ModelConfigOverride;

    #[test]
    fn minimal_manifest_requires_primary_only() {
        let root = TempRoot::new("minimal");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/only_primary.gguf");
        root.write(
            "models/manifest.toml",
            r#"
[[models]]
id = "custom_primary"
path = "models/only_primary.gguf"
capabilities = ["chat"]
"#,
        );

        let config = EngineConfig::default();
        let supervisor =
            ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).unwrap();
        assert_eq!(supervisor.primary_model_id(), "custom_primary");
        let available = supervisor
            .available_models()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(available, vec!["custom_primary"]);
        assert_eq!(
            supervisor.default_model_for_capability("chat").unwrap(),
            "custom_primary"
        );
        for cap in [
            "vision",
            "ocr",
            "embeddings",
            "image_generation",
            "upscale",
            "segmentation",
            "visual_features",
        ] {
            assert!(supervisor.default_model_for_capability(cap).is_err());
        }
    }

    #[test]
    fn config_can_disable_change_and_enforce_single_model_mode() {
        let root = TempRoot::new("config-overrides");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("runtimes/llama.cpp/llama-ocr2/bin/llama-server");
        root.touch("runtimes/onnxruntime/lib/libonnxruntime.so");
        root.touch("models/chat_a.gguf");
        root.touch("models/chat_b.gguf");
        root.touch("models/chat_b_alt.gguf");
        root.touch("models/think.gguf");
        root.touch("models/ocr.gguf");
        root.touch("models/embed.gguf");
        root.touch("models/seg.onnx");
        root.write(
            "models/manifest.toml",
            r#"
[lifecycle]
primary_model = "chat_a"

[[models]]
id = "chat_a"
path = "models/chat_a.gguf"
tier = "always_on_gpu"
capabilities = ["chat"]

[[models]]
id = "chat_b"
path = "models/chat_b.gguf"
capabilities = ["chat", "vision"]

[[models]]
id = "think_m"
path = "models/think.gguf"
capabilities = ["chat", "thinking"]

[[models]]
id = "ocr_m"
backend = "llama_ocr2"
path = "models/ocr.gguf"
capabilities = ["ocr", "vision"]

[[models]]
id = "embed_m"
path = "models/embed.gguf"
capabilities = ["embeddings"]

[[models]]
id = "seg_m"
backend = "onnx"
path = "models/seg.onnx"
capabilities = ["segmentation"]
"#,
        );

        let mut config = EngineConfig::default();
        config.primary_model = Some("chat_b".to_string());
        config.disabled_models = vec!["ocr_m".to_string(), "seg_m".to_string()];
        config.models.insert(
            "think_m".to_string(),
            ModelConfigOverride {
                enabled: Some(false),
                ..Default::default()
            },
        );
        config.models.insert(
            "chat_b".to_string(),
            ModelConfigOverride {
                path: Some("models/chat_b_alt.gguf".to_string()),
                ..Default::default()
            },
        );

        let supervisor =
            ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).unwrap();
        assert_eq!(supervisor.primary_model_id(), "chat_b");
        assert_eq!(
            supervisor.find_available_model("chat_b").unwrap().path,
            "models/chat_b_alt.gguf"
        );
        let available = supervisor
            .available_models()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(available, vec!["chat_a", "chat_b", "embed_m"]);
        assert!(supervisor.find_available_model("ocr_m").is_none());
        assert!(supervisor.find_available_model("think_m").is_none());
        assert!(supervisor.find_available_model("seg_m").is_none());
        assert!(
            supervisor
                .explain_unavailable_model("ocr_m")
                .contains("disabled")
        );

        config.single_model_mode = true;
        let single = ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).unwrap();
        let single_available = single
            .available_models()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(single_available, vec!["chat_b"]);
        assert!(single.default_model_for_capability("embeddings").is_err());
    }

    #[test]
    fn disabled_or_non_chat_primary_is_rejected() {
        let root = TempRoot::new("bad-primary");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.touch("models/embed.gguf");
        root.write(
            "models/manifest.toml",
            r#"
[lifecycle]
primary_model = "primary"

[[models]]
id = "primary"
enabled = false
path = "models/primary.gguf"
capabilities = ["chat"]

[[models]]
id = "embed"
path = "models/embed.gguf"
capabilities = ["embeddings"]
"#,
        );

        let mut config = EngineConfig::default();
        assert!(ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).is_err());

        config.primary_model = Some("embed".to_string());
        assert!(ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).is_err());
    }

    #[test]
    fn ollama_idle_unload_and_lifecycle_config_work() {
        assert!(!should_idle_unload(false, false, 180, 0, Some(500)));
        assert!(!should_idle_unload(true, true, 180, 0, Some(500)));
        assert!(!should_idle_unload(true, false, 0, 0, Some(500)));
        assert!(!should_idle_unload(true, false, 180, 1, Some(500)));
        assert!(!should_idle_unload(true, false, 180, 0, Some(179)));
        assert!(!should_idle_unload(true, false, 180, 0, None));
        assert!(should_idle_unload(true, false, 180, 0, Some(180)));

        let root = TempRoot::new("ollama-lifecycle");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.write(
            "models/manifest.toml",
            r#"
[lifecycle]
primary_model = "primary"
always_load_when_idle = false
idle_unload_secs = 90

[[models]]
id = "primary"
path = "models/primary.gguf"
capabilities = ["chat"]
"#,
        );
        let mut config = EngineConfig::default();
        let sup = ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).unwrap();
        assert!(!sup.always_load_when_idle);
        assert_eq!(sup.idle_unload_secs, 90);

        config.always_load_when_idle = Some(true);
        config.idle_unload_secs = Some(420);
        let overridden = ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).unwrap();
        assert!(overridden.always_load_when_idle);
        assert_eq!(overridden.idle_unload_secs, 420);
    }

    #[test]
    fn request_named_model_promotes_to_primary_and_profile_exports() {
        let root = TempRoot::new("dynamic-primary-profile");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/chat_a.gguf");
        root.touch("models/chat_b.gguf");
        root.write(
            "models/manifest.toml",
            r#"
[lifecycle]
primary_model = "chat_a"

[[models]]
id = "chat_a"
path = "models/chat_a.gguf"
capabilities = ["chat"]

[[models]]
id = "chat_b"
path = "models/chat_b.gguf"
purpose = "Imported reasoning model"
capabilities = ["chat", "thinking"]
recommended_ctx = 32768
"#,
        );
        let config = EngineConfig::default();
        let sup = ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).unwrap();
        assert_eq!(sup.primary_model_id(), "chat_a");
        sup.activate_request_primary("chat_b");
        assert_eq!(sup.primary_model_id(), "chat_b");
        assert_eq!(sup.configured_primary_model_id(), "chat_a");
        sup.unload_to_idle();
        assert_eq!(sup.primary_model_id(), "chat_a");

        let profile = sup.export_model_profile("chat_b", true).unwrap();
        assert_eq!(profile.id, "chat_b");
        assert_eq!(profile.set_as_primary, Some(true));
        let mut imported_cfg = EngineConfig::default();
        imported_cfg
            .models
            .insert(profile.id.clone(), (&profile).into());
        imported_cfg.primary_model = Some(profile.id.clone());
        let sup2 = ModelSupervisor::load(root.path.clone(), &imported_cfg, dummy_hardware()).unwrap();
        assert_eq!(sup2.configured_primary_model_id(), "chat_b");
    }

    #[test]
    fn extract_chat_completion_text_handles_thinking_outputs() {
        assert_eq!(
            extract_chat_completion_text(&json!({
                "choices": [{"finish_reason": "stop", "message": {"content": "Final answer"}}]
            })),
            "Final answer"
        );
        assert_eq!(
            extract_chat_completion_text(&json!({
                "choices": [{"finish_reason": "stop", "message": {"content": "<think>\nstep 1\n</think>\n\ndef f(): pass"}}]
            })),
            "def f(): pass"
        );
        assert_eq!(
            extract_chat_completion_text(&json!({
                "choices": [{"finish_reason": "length", "message": {"content": "", "reasoning_content": "half thought"}}]
            })),
            "[Incomplete reasoning — increase max_tokens]\nhalf thought"
        );
        assert_eq!(
            extract_chat_completion_text(&json!({
                "choices": [{"finish_reason": "stop", "message": {"content": "", "reasoning_content": "only reasoning"}}]
            })),
            "only reasoning"
        );
        assert_eq!(
            strip_think_prefix("<think>\n</think>\n\ndef clamp(): pass", false),
            "def clamp(): pass"
        );
        let mut msgs = vec![json!({"role": "user", "content": "hi"})];
        apply_concise_and_thinking_controls(&mut msgs, true, true, true);
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["content"], "<think>\n</think>\n\n");
    }

    #[test]
    fn normalize_process_cpu_pct_scales_to_host_capacity() {
        assert_eq!(normalize_process_cpu_pct(396.0, 8), 49.5);
        assert_eq!(normalize_process_cpu_pct(0.0, 8), 0.0);
        assert_eq!(normalize_process_cpu_pct(-5.0, 8), 0.0);
        assert_eq!(normalize_process_cpu_pct(f32::NAN, 8), 0.0);
        assert_eq!(normalize_process_cpu_pct(900.0, 8), 100.0);
        assert_eq!(normalize_process_cpu_pct(150.0, 0), 100.0);
    }

    #[test]
    fn upscale_model_does_not_require_vae_or_encoder() {
        let root = TempRoot::new("upscale-assets");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("runtimes/stable-diffusion.cpp/sd-cli");
        root.touch("models/primary.gguf");
        root.touch("models/utils/upscale/4x-UltraSharp.pth");
        root.write(
            "models/manifest.toml",
            r#"
[[models]]
id = "primary"
path = "models/primary.gguf"
capabilities = ["chat"]

[[models]]
id = "ultrasharp_upscale"
backend = "stable_diffusion"
path = "models/utils/upscale/4x-UltraSharp.pth"
capabilities = ["upscale"]
"#,
        );
        let sup = ModelSupervisor::load(root.path.clone(), &EngineConfig::default(), dummy_hardware())
            .unwrap();
        assert_eq!(
            sup.default_model_for_capability("upscale").unwrap(),
            "ultrasharp_upscale"
        );
    }
}
