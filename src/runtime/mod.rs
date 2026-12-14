use crate::hardware::{
    GamingStatus, HardwareProfile, check_gaming_and_power_with_vram, current_free_vram_mib,
};
use anyhow::{Context, Result, bail};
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

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestLifecycle {
    pub primary_model: Option<String>,
    pub gaming_poll_interval_secs: Option<u64>,
    pub gaming_vram_trigger_mib: Option<u64>,
    pub gaming_reload_cooldown_secs: Option<u64>,
    pub min_free_vram_for_reload_mib: Option<u64>,
    pub gaming_process_hints: Option<Vec<String>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestModel {
    pub id: String,
    pub backend: Option<String>,
    pub path: String,
    pub mmproj_path: Option<String>,
    pub vae_path: Option<String>,
    pub encoder_model_id: Option<String>,
    pub prompt_model_id: Option<String>,
    pub size_mib: f64,
    pub mmproj_size_mib: Option<f64>,
    pub tier: String,
    #[allow(dead_code)]
    pub capabilities: Option<Vec<String>>,
    pub recommended_ctx: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub kv_in_ram: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineRuntimeStatus {
    pub active_gpu_model: Option<String>,
    pub gaming_mode: bool,
    pub gaming_reason: Option<String>,
    pub on_ac_power: bool,
    pub warnings: Vec<String>,
}

pub struct ImageGenerationResult {
    pub output_path: PathBuf,
    pub bytes: Vec<u8>,
    pub model_chain: Vec<String>,
}

struct ManagedChild {
    model_id: String,
    #[allow(dead_code)]
    port: u16,
    child: Child,
}

pub struct ModelSupervisor {
    pub root_dir: PathBuf,
    pub manifest: ManifestFile,
    pub hardware: HardwareProfile,
    pub single_model_mode: bool,
    pub primary_port: u16,
    pub operation_gate: tokio::sync::Mutex<()>,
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
}

struct InferenceGuard<'a>(&'a ModelSupervisor);

impl Drop for InferenceGuard<'_> {
    fn drop(&mut self) {
        self.0.active_inference_count.fetch_sub(1, Ordering::SeqCst);
        *self.0.gaming_last_used_at.lock().unwrap() = Some(Instant::now());
    }
}

impl ModelSupervisor {
    pub fn load(
        root_dir: PathBuf,
        manifest_path: &Path,
        hardware: HardwareProfile,
        single_model_mode: bool,
    ) -> Result<Arc<Self>> {
        let full_manifest = if manifest_path.is_absolute() {
            manifest_path.to_path_buf()
        } else {
            root_dir.join(manifest_path)
        };
        let raw = std::fs::read_to_string(&full_manifest)
            .with_context(|| format!("Failed to read {}", full_manifest.display()))?;
        let manifest: ManifestFile = toml::from_str(&raw)?;

        let mut init_warnings = Vec::new();
        for m in &manifest.models {
            if matches!(
                m.backend.as_deref().unwrap_or("llama"),
                "llama" | "llama_ocr2"
            ) && (m.tier == "always_on_gpu" || m.tier == "on_demand")
            {
                let fit = hardware.assess_model_fit(
                    &m.id,
                    m.size_mib,
                    m.mmproj_size_mib.unwrap_or(0.0),
                    single_model_mode,
                );
                if let Some(w) = fit.warning {
                    init_warnings.push(w);
                }
            }
        }

        Ok(Arc::new(Self {
            root_dir,
            manifest,
            hardware,
            single_model_mode,
            primary_port: 18081,
            operation_gate: tokio::sync::Mutex::new(()),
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
        }))
    }

    pub fn primary_model_id(&self) -> String {
        self.manifest
            .lifecycle
            .as_ref()
            .and_then(|l| l.primary_model.clone())
            .unwrap_or_else(|| "qwen3_vl_4b_primary".to_string())
    }

    pub fn find_model(&self, id: &str) -> Option<&ManifestModel> {
        self.manifest.models.iter().find(|m| m.id == id)
    }

    fn resolve_rel_path(&self, rel: &str) -> PathBuf {
        let p = PathBuf::from(rel);
        if p.is_absolute() {
            p
        } else {
            self.root_dir.join(p)
        }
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
            .find_model(&target_id)
            .with_context(|| format!("Unknown model id '{target_id}'"))?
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
        let fit = self.hardware.assess_model_fit_with_vram(
            &model.id,
            model.size_mib,
            model.mmproj_size_mib.unwrap_or(0.0),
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
        let mm_path = model
            .mmproj_path
            .as_ref()
            .map(|p| self.resolve_rel_path(p).display().to_string());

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
            let safe_nkvo = model.kv_in_ram.unwrap_or(fit.use_nkvo) || fit.use_nkvo;
            (
                fit.recommended_ctx.min(model_ctx),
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
        }
    }

    pub fn shutdown_all(&self) {
        self.unload_gpu_model();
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

    pub fn poll_gaming_tick(&self) -> GamingStatus {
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
            }
            if !busy_or_recent {
                self.unload_gpu_model();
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
                tracing::info!("Gaming Mode ended; reloading primary model");
                let primary = self.primary_model_id();
                let _ = self.ensure_gpu_model(&primary);
            }
        }
        status
    }

    pub fn status(&self) -> EngineRuntimeStatus {
        let active_gpu_model = self
            .gpu_proc
            .lock()
            .unwrap()
            .as_ref()
            .map(|p| p.model_id.clone())
            .or_else(|| {
                (*self.attached_external_gpu.lock().unwrap()
                    || is_local_port_alive(self.primary_port))
                .then(|| format!("{} (external/serve)", self.primary_model_id()))
            });
        EngineRuntimeStatus {
            active_gpu_model,
            gaming_mode: *self.gaming_active.lock().unwrap(),
            gaming_reason: self.gaming_reason.lock().unwrap().clone(),
            on_ac_power: *self.on_ac_power.lock().unwrap(),
            warnings: self.warnings.lock().unwrap().clone(),
        }
    }

    pub async fn wait_server_ready(&self, port: u16, timeout_secs: u64) -> Result<()> {
        let url = format!("http://127.0.0.1:{port}/health");
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        while Instant::now() < deadline {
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
            Ok(v) => Ok(v),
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

    async fn run_ephemeral_chat_completion(
        &self,
        model_id: &str,
        messages: Vec<Value>,
        temperature: f32,
        max_tokens: u32,
    ) -> Result<Value> {
        struct DropKill(Option<ManagedChild>);
        impl Drop for DropKill {
            fn drop(&mut self) {
                if let Some(mut mc) = self.0.take() {
                    let _ = mc.child.kill();
                    let _ = mc.child.wait();
                }
            }
        }

        let model = self
            .find_model(model_id)
            .with_context(|| format!("Unknown model id '{model_id}'"))?
            .clone();
        let ephemeral_port = self.primary_port + 10;
        let live_free = current_free_vram_mib().or(Some(0));
        let (mc, _ctx, _ngl, _nkvo, _cpu_only) =
            self.spawn_llama_on_port(&model, ephemeral_port, true, live_free, false)?;
        let mut handle = DropKill(Some(mc));
        if let Err(first_err) = self.wait_server_ready(ephemeral_port, 90).await {
            tracing::warn!(
                "Ephemeral GPU/hybrid consult failed ({first_err}); retrying CPU/RAM offload"
            );
            drop(handle);
            let (mc2, ..) =
                self.spawn_llama_on_port(&model, ephemeral_port, true, live_free, true)?;
            handle = DropKill(Some(mc2));
            self.wait_server_ready(ephemeral_port, 120).await?;
        }
        let res = self
            .post_chat_completions(ephemeral_port, model_id, messages, temperature, max_tokens)
            .await;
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
        let is_ocr = self
            .find_model(model_id)
            .is_some_and(|model| model.backend.as_deref() == Some("llama_ocr2"));
        let (top_p, min_p, repeat_penalty, presence_penalty, frequency_penalty) = if is_ocr {
            (1.0, 0.0, 1.0, 0.0, 0.0)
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

    pub async fn embed_texts(&self, model_id: &str, inputs: &[String]) -> Result<Value> {
        let _operation = self.operation_gate.lock().await;
        self.active_inference_count.fetch_add(1, Ordering::SeqCst);
        let _guard = InferenceGuard(self);
        let model = self
            .find_model(model_id)
            .with_context(|| format!("Unknown model id '{model_id}'"))?;
        if model.backend.as_deref().unwrap_or("llama") != "llama"
            || !model
                .capabilities
                .as_ref()
                .is_some_and(|caps| caps.iter().any(|c| c == "embeddings"))
        {
            bail!("Model '{model_id}' is not configured for embeddings");
        }

        self.ensure_gpu_model(model_id)?;
        if let Err(first_err) = self.wait_server_ready(self.primary_port, 60).await {
            tracing::warn!("Embedding model startup failed ({first_err}); retrying on CPU/RAM");
            self.ensure_gpu_model_with_offload(model_id, true)?;
            self.wait_server_ready(self.primary_port, 90).await?;
        }
        let body = match self.post_embeddings(self.primary_port, inputs).await {
            Ok(body) => body,
            Err(first_err) => {
                tracing::warn!("Embedding request failed ({first_err}); retrying on CPU/RAM");
                self.ensure_gpu_model_with_offload(model_id, true)?;
                self.wait_server_ready(self.primary_port, 90).await?;
                self.post_embeddings(self.primary_port, inputs).await?
            }
        };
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
        let model = self
            .find_model(model_id)
            .with_context(|| format!("Unknown model id '{model_id}'"))?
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
            .with_context(|| format!("Image encoder '{encoder_id}' is not configured"))?;
        let mut final_prompt = prompt.trim().to_string();
        let mut model_chain = Vec::new();
        if enhance_prompt {
            if let Some(prompt_model_id) = model.prompt_model_id.as_deref() {
                let prompt_model = self.find_model(prompt_model_id).with_context(|| {
                    format!("Prompt model '{prompt_model_id}' is not configured")
                })?;
                if prompt_model
                    .capabilities
                    .as_ref()
                    .is_some_and(|caps| caps.iter().any(|cap| cap == "chat"))
                {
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
        let restore = if !*self.gaming_active.lock().unwrap() {
            self.ensure_gpu_model(&self.primary_model_id())
        } else {
            Ok(())
        };
        if let Err(error) = restore {
            tracing::warn!("Could not restore primary model after image generation: {error}");
        }
        Ok(ImageGenerationResult {
            output_path,
            bytes: command_result?,
            model_chain,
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
        let model = self
            .find_model(model_id)
            .with_context(|| format!("Unknown model id '{model_id}'"))?;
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
        Ok(result)
    }

    pub async fn chat_completion(
        &self,
        model_id: Option<&str>,
        messages: Vec<Value>,
        temperature: f32,
        max_tokens: u32,
    ) -> Result<String> {
        let _operation = self.operation_gate.lock().await;
        let body = self
            .chat_completion_raw(model_id, messages, temperature, max_tokens)
            .await?;
        let text = body
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        Ok(text)
    }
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

fn truncate(value: &str, max_chars: usize) -> String {
    let mut chars = value.chars();
    let prefix = chars.by_ref().take(max_chars).collect::<String>();
    if chars.next().is_some() {
        format!("{prefix}…")
    } else {
        prefix
    }
}
