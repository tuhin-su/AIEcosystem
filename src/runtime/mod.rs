use crate::config::{
    BrainModulesConfig, EngineConfig, ExternalProviderConfig, ExternalProviderKind, LogConfig,
    LogLevel, ModelProfile, SecretStore, StorageConfig,
};
use crate::hardware::{
    GamingStatus, HardwareProfile, check_gaming_and_power_with_vram, current_free_vram_mib,
    query_gpu_compute_vram_by_pid, query_live_gpu_telemetry,
};
use crate::logging::{AiecoLogger, FlowTrace, sanitize_single_line};
use anyhow::{Context, Result, bail};
use arc_swap::ArcSwap;
use base64::Engine;
use dashmap::DashMap;
use parking_lot::{Mutex, RwLock};
use reqwest::Client;
use serde_json::{Value, json};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc};
use std::time::{Duration, Instant};
use sysinfo::{ProcessesToUpdate, System};
use tokio::sync::broadcast;
use tokio::sync::Semaphore;

mod brain;
mod enums;
mod external;
mod lifecycle;
mod manifest;
mod media;
mod telemetry;

pub use brain::{InternalDelegationRequest, parse_internal_delegations};
use brain::{
    extract_latest_image_from_messages, format_model_brain_line, format_model_mini_line,
    inject_internal_brain_system_prompt, model_delegation_param_spec, split_data_url,
    soul::{
        SoulMemoryEntry, append_soul_memory, build_soul_system_block, clear_soul_memories,
        inject_soul_system_prompt, knn_recall_memories, lexical_knn_score, load_soul_memories,
        parse_and_strip_soul_memories, parse_recall_requests, read_soul_markdown,
        reinforce_soul_memories, resolve_soul_path, strip_recall_tags, write_soul_markdown,
    },
};
pub use enums::{OpenAiChatResponse, PlacementTarget};
pub use external::{ExternalEndpointSpec, ExternalProviderClient};
pub use lifecycle::{EphemeralServerHandle, OwnedChatLease, OwnedInferenceGuard};
use lifecycle::ManagedChild;
pub use manifest::{DEFAULT_IDLE_UNLOAD_SECS, ManifestFile, ManifestModel};
use manifest::default_tier;
pub use media::{ImageGenerationResult, ImageUpscaleResult};
pub use telemetry::{EngineRuntimeStatus, LiveDebugEvent, LiveProcessEntry, LivePsSnapshot};

pub use crate::onnx::OnnxTaskOptions;

#[derive(Debug, Clone, Default)]
pub struct EmbeddingOptions {
    pub dimensions: Option<usize>,
    pub task_type: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ImageGenerationOptions {
    pub ref_images_base64: Vec<String>,
    pub init_image_base64: Option<String>,
    pub strength: Option<f32>,
    pub steps: Option<u32>,
    pub cfg_scale: Option<f32>,
    pub guidance: Option<f32>,
    pub sampling_method: Option<String>,
    pub scheduler: Option<String>,
    pub vae_tiling: Option<bool>,
    pub seed: Option<i64>,
    pub negative_prompt: Option<String>,
    pub mask_image_base64: Option<String>,
    pub control_image_base64: Option<String>,
    pub control_strength: Option<f32>,
    pub control_type: Option<String>,
    pub control_net_path: Option<String>,
    pub loras: Option<Vec<String>>,
}

pub fn split_lora_target_and_weight(raw: &str) -> (&str, Option<&str>) {
    let s = raw.trim();
    if let Some((left, right)) = s.rsplit_once(':') {
        let right_t = right.trim();
        let is_scheme = right_t.starts_with("//");
        let is_weight_file = ["safetensors", "gguf", "pt", "bin"]
            .iter()
            .any(|ext| right_t.to_ascii_lowercase().ends_with(&format!(".{ext}")));
        if !is_scheme && !is_weight_file {
            return (left.trim(), Some(right_t));
        }
    }
    (s, None)
}

pub fn parse_lora_tag_entry(raw: &str) -> Result<String> {
    let mut s = raw.trim();
    if let Some(inner) = s.strip_prefix("<lora:").and_then(|v| v.strip_suffix('>')) {
        s = inner.trim();
    }
    if s.is_empty() {
        bail!("LoRA name cannot be empty");
    }
    let (raw_stem, weight_part) = split_lora_target_and_weight(s);
    if raw_stem.contains('\\') || raw_stem.contains("..") {
        bail!("Invalid LoRA name '{raw_stem}'");
    }
    let is_hf_spec = raw_stem.starts_with("http://")
        || raw_stem.starts_with("https://")
        || (!raw_stem.starts_with('/') && raw_stem.contains('/'));
    let stem = if is_hf_spec {
        if raw_stem.starts_with('/') || raw_stem.is_empty() {
            bail!("Invalid LoRA name '{raw_stem}'");
        }
        raw_stem
    } else {
        let local = ["safetensors", "gguf", "pt", "bin"]
            .iter()
            .fold(raw_stem, |acc, ext| {
                acc.strip_suffix(&format!(".{ext}")).unwrap_or(acc)
            })
            .trim();
        if local.is_empty() || local.contains('/') {
            bail!("Invalid LoRA name '{raw_stem}'");
        }
        local
    };
    if let Some(w_str) = weight_part {
        let w: f32 = w_str
            .parse()
            .with_context(|| format!("Invalid LoRA weight '{w_str}' for '{stem}'"))?;
        if !w.is_finite() || !(-5.0..=5.0).contains(&w) {
            bail!("LoRA weight for '{stem}' must be between -5.0 and 5.0");
        }
        Ok(format!("{stem}:{w}"))
    } else {
        Ok(stem.to_string())
    }
}

pub fn parse_lora_list_value(raw: Option<&Value>) -> Result<Option<Vec<String>>> {
    let Some(val) = raw.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let mut out = Vec::new();
    match val {
        Value::String(s) => {
            for part in s.split(',') {
                let trimmed = part.trim();
                if !trimmed.is_empty() {
                    out.push(parse_lora_tag_entry(trimmed)?);
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                match item {
                    Value::String(s) if !s.trim().is_empty() => {
                        out.push(parse_lora_tag_entry(s)?);
                    }
                    Value::Object(map) => {
                        if let Some(name) = map.get("name").or_else(|| map.get("id")).and_then(Value::as_str) {
                            let w = map.get("weight").or_else(|| map.get("scale")).and_then(Value::as_f64);
                            let formatted = match w {
                                Some(val) => format!("{name}:{val}"),
                                None => name.to_string(),
                            };
                            out.push(parse_lora_tag_entry(&formatted)?);
                        } else {
                            for (k, v) in map {
                                if let Some(w) = v.as_f64() {
                                    out.push(parse_lora_tag_entry(&format!("{k}:{w}"))?);
                                }
                            }
                        }
                    }
                    _ => bail!("Each entry in 'loras' must be a string or object"),
                }
            }
        }
        Value::Object(map) => {
            if let Some(name) = map.get("name").or_else(|| map.get("id")).and_then(Value::as_str) {
                let w = map.get("weight").or_else(|| map.get("scale")).and_then(Value::as_f64);
                let formatted = match w {
                    Some(val) => format!("{name}:{val}"),
                    None => name.to_string(),
                };
                out.push(parse_lora_tag_entry(&formatted)?);
            } else {
                for (k, v) in map {
                    let w = v.as_f64().with_context(|| format!("LoRA '{k}' weight must be numeric"))?;
                    out.push(parse_lora_tag_entry(&format!("{k}:{w}"))?);
                }
            }
        }
        _ => bail!("'loras' must be a string, array, or object"),
    }
    Ok(if out.is_empty() { None } else { Some(out) })
}

pub fn list_available_loras_in_dir(dir: &Path) -> Vec<(String, u64)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()) else {
            continue;
        };
        if !matches!(ext.as_str(), "safetensors" | "gguf" | "pt" | "bin") {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            items.push((stem.to_string(), size));
        }
    }
    items.sort_by(|a, b| a.0.cmp(&b.0));
    items
}

const KNOWN_EMBED_PREFIXES: [&str; 4] = [
    "search_query:",
    "search_document:",
    "clustering:",
    "classification:",
];

fn prepare_embedding_inputs(inputs: &[String], task_type: Option<&str>) -> Result<Vec<String>> {
    let prefix = match task_type.map(str::trim).filter(|s| !s.is_empty()) {
        None => return Ok(inputs.to_vec()),
        Some(t) => match t.to_ascii_lowercase().as_str() {
            "search_query" | "query" => "search_query:",
            "search_document" | "document" | "doc" => "search_document:",
            "clustering" | "cluster" => "clustering:",
            "classification" | "classify" => "classification:",
            other => bail!(
                "Unsupported embedding task_type '{other}'. Use search_query, search_document, clustering, or classification."
            ),
        },
    };
    Ok(inputs
        .iter()
        .map(|text| {
            let trimmed = text.trim_start();
            if KNOWN_EMBED_PREFIXES
                .iter()
                .any(|p| trimmed.starts_with(p))
            {
                text.clone()
            } else {
                format!("{prefix} {text}")
            }
        })
        .collect())
}

fn truncate_and_normalize_embedding(mut vec: Vec<f32>, dimensions: Option<usize>) -> Vec<f32> {
    if let Some(dim) = dimensions
        && dim > 0
        && dim < vec.len()
    {
        vec.truncate(dim);
        let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm.is_finite() && norm > 0.0 {
            for v in &mut vec {
                *v /= norm;
            }
        }
    }
    vec
}

const VALID_SD_SAMPLERS: [&str; 21] = [
    "euler",
    "euler_a",
    "heun",
    "dpm2",
    "dpm++2s_a",
    "dpm++2m",
    "dpm++2mv2",
    "ipndm",
    "ipndm_v",
    "lcm",
    "ddim_trailing",
    "tcd",
    "res_multistep",
    "res_2s",
    "er_sde",
    "euler_cfg_pp",
    "euler_a_cfg_pp",
    "euler_ge",
    "dpm++2m_sde",
    "dpm++2m_sde_bt",
    "lms",
];

struct TempFilesGuard(Vec<PathBuf>);

impl Drop for TempFilesGuard {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn write_temp_png_from_base64(raw_b64: &str, dest: &Path) -> Result<()> {
    let (_, encoded) = split_data_url(raw_b64.trim()).unwrap_or(("image/png", raw_b64.trim()));
    let raw_bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .context("Failed to decode base64 input image")?;
    // Fast path: if already a valid PNG, write raw bytes directly without decode/re-encode overhead.
    if raw_bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        std::fs::write(dest, &raw_bytes)
            .with_context(|| format!("Failed to write temporary input PNG {}", dest.display()))?;
        return Ok(());
    }
    let decoded = image::load_from_memory(&raw_bytes).context("Failed to decode input image")?;
    decoded
        .save_with_format(dest, image::ImageFormat::Png)
        .with_context(|| format!("Failed to write temporary input PNG {}", dest.display()))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_sd_image_gen_args(
    model_path: &str,
    encoder_path: &str,
    encoder_mmproj_path: Option<&str>,
    vae_path: &str,
    clip_l_path: Option<&str>,
    lora_dir_path: Option<&str>,
    default_loras: Option<&[String]>,
    model_architecture: Option<&str>,
    encoder_architecture: Option<&str>,
    prompt: &str,
    width: u32,
    height: u32,
    threads: &str,
    external_primary: bool,
    ref_image_paths: &[String],
    init_image_path: Option<&str>,
    mask_image_path: Option<&str>,
    control_image_path: Option<&str>,
    options: &ImageGenerationOptions,
    output_path: &str,
) -> Result<Vec<String>> {
    let is_chroma = matches!(model_architecture, Some("chroma"));
    let is_kontext = matches!(
        model_architecture,
        Some("flux_kontext" | "kontext" | "flux1_kontext")
    );
    let is_qwen_image = matches!(
        model_architecture,
        Some("qwen_image" | "qwen_image_edit" | "qwen2vl_image")
    );
    let uses_t5xxl = is_chroma
        || is_kontext
        || matches!(model_architecture, Some("flux1" | "flux"))
        || matches!(encoder_architecture, Some("t5xxl"));
    let mut effective_prompt = prompt.to_string();
    let requested_loras = options
        .loras
        .as_deref()
        .filter(|l| !l.is_empty())
        .or(default_loras);
    if let Some(loras) = requested_loras
        && !loras.is_empty()
        && !effective_prompt.contains("<lora:")
    {
        for lora in loras {
            let trimmed = lora.trim();
            if !trimmed.is_empty() {
                if trimmed.contains(':') {
                    effective_prompt.push_str(&format!(" <lora:{trimmed}>"));
                } else {
                    effective_prompt.push_str(&format!(" <lora:{trimmed}:1.0>"));
                }
            }
        }
    }
    let has_lightning_4 = effective_prompt.contains("Lightning-4steps");
    let has_lightning_8 = effective_prompt.contains("Lightning-8steps");
    let has_nsfw_lora = effective_prompt.contains("nsfw-lora")
        || effective_prompt.contains("Snofs")
        || effective_prompt.contains("SEXGOD");
    let steps = options
        .steps
        .unwrap_or(if is_chroma {
            24
        } else if is_kontext {
            20
        } else if is_qwen_image {
            if has_lightning_4 {
                4
            } else if has_lightning_8 {
                8
            } else {
                16
            }
        } else {
            16
        })
        .clamp(1, 100);
    let cfg_scale = options
        .cfg_scale
        .unwrap_or(if is_chroma {
            3.8
        } else if is_qwen_image {
            if has_lightning_4 || has_lightning_8 {
                1.0
            } else if has_nsfw_lora {
                3.5
            } else {
                2.5
            }
        } else {
            1.0
        })
        .clamp(0.0, 30.0);
    let encoder_flag = if uses_t5xxl { "--t5xxl" } else { "--llm" };
    let sampler = match options.sampling_method.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => {
            if !VALID_SD_SAMPLERS.contains(&s) {
                bail!("Unsupported sampling_method '{s}'");
            }
            s.to_string()
        }
        None => "euler".to_string(),
    };
    let wants_lora_dir = effective_prompt.contains("<lora:");
    let mut args = vec![
        "--diffusion-model".to_string(),
        model_path.to_string(),
        encoder_flag.to_string(),
        encoder_path.to_string(),
        "--vae".to_string(),
        vae_path.to_string(),
        "--prompt".to_string(),
        effective_prompt,
        "--steps".to_string(),
        steps.to_string(),
        "--cfg-scale".to_string(),
        format!("{cfg_scale:.2}"),
        "--sampling-method".to_string(),
        sampler,
        "--width".to_string(),
        width.to_string(),
        "--height".to_string(),
        height.to_string(),
        "--threads".to_string(),
        threads.to_string(),
    ];
    if let Some(mmproj) = encoder_mmproj_path.map(str::trim).filter(|s| !s.is_empty()) {
        args.push("--llm_vision".to_string());
        args.push(mmproj.to_string());
    }
    if let Some(clip_l) = clip_l_path.map(str::trim).filter(|s| !s.is_empty()) {
        args.push("--clip_l".to_string());
        args.push(clip_l.to_string());
    }
    if wants_lora_dir
        && let Some(lora_dir) = lora_dir_path.map(str::trim).filter(|s| !s.is_empty())
    {
        args.push("--lora-model-dir".to_string());
        args.push(lora_dir.to_string());
    }
    if let Some(neg) = options.negative_prompt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        args.push("-n".to_string());
        args.push(neg.to_string());
    }
    if is_chroma {
        args.push("--model-args".to_string());
        args.push("chroma_use_dit_mask=false".to_string());
    } else if is_qwen_image {
        args.push("--model-args".to_string());
        args.push("qwen_image_zero_cond_t=true".to_string());
        args.push("--flow-shift".to_string());
        args.push("3".to_string());
        args.push("--attn-type".to_string());
        args.push("off,diffusion=flash".to_string());
    }
    if let Some(guidance) = options.guidance.or_else(|| is_kontext.then_some(2.5)) {
        args.push("--guidance".to_string());
        args.push(format!("{:.2}", guidance.clamp(0.0, 30.0)));
    }
    if let Some(sched) = options.scheduler.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        args.push("--scheduler".to_string());
        args.push(sched.to_string());
    }
    if options.vae_tiling == Some(true) {
        args.push("--vae-tiling".to_string());
    }
    if let Some(seed) = options.seed {
        args.push("--seed".to_string());
        args.push(seed.to_string());
    }
    if is_chroma && init_image_path.is_none() && !ref_image_paths.is_empty() {
        args.push("-i".to_string());
        args.push(ref_image_paths[0].clone());
        args.push("--strength".to_string());
        args.push(format!("{:.3}", options.strength.unwrap_or(0.72).clamp(0.0, 1.0)));
    } else {
        for ref_path in ref_image_paths {
            args.push("-r".to_string());
            args.push(ref_path.clone());
        }
    }
    if let Some(init_path) = init_image_path {
        args.push("-i".to_string());
        args.push(init_path.to_string());
        if let Some(s) = options.strength {
            args.push("--strength".to_string());
            args.push(format!("{:.3}", s.clamp(0.0, 1.0)));
        }
    }
    if let Some(mask_path) = mask_image_path {
        args.push("--mask".to_string());
        args.push(mask_path.to_string());
    }
    if let Some(ctrl_path) = control_image_path {
        if let Some(cn_path) = options.control_net_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            args.push("--control-net".to_string());
            args.push(cn_path.to_string());
        }
        if let Some(ct) = options.control_type.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            args.push("--control-type".to_string());
            args.push(ct.to_string());
        }
        args.push("--control-image".to_string());
        args.push(ctrl_path.to_string());
        if let Some(cs) = options.control_strength {
            args.push("--control-strength".to_string());
            args.push(format!("{:.3}", cs.clamp(0.0, 2.0)));
        }
    }
    if external_primary {
        args.push("--backend".to_string());
        args.push("cpu".to_string());
    } else {
        args.push("--offload-to-cpu".to_string());
        args.push("--max-vram".to_string());
        args.push("5".to_string());
    }
    args.push("--output".to_string());
    args.push(output_path.to_string());
    Ok(args)
}

pub struct ModelSupervisor {
    pub root_dir: PathBuf,
    pub manifest: ManifestFile,
    pub hardware: HardwareProfile,
    pub single_model_mode: bool,
    pub data_dir: PathBuf,
    brain_config: RwLock<BrainModulesConfig>,
    log_config: RwLock<LogConfig>,
    storage_config: RwLock<StorageConfig>,
    logger: RwLock<Option<Arc<AiecoLogger>>>,
    soul_path: RwLock<PathBuf>,
    soul_memory_path: PathBuf,
    secrets_file: PathBuf,
    external_providers: RwLock<std::collections::BTreeMap<String, ExternalProviderConfig>>,
    dynamic_models: RwLock<Vec<ManifestModel>>,
    // O(1) model lookup index
    model_index: RwLock<HashMap<String, ManifestModel>>,
    dynamic_loras: RwLock<std::collections::BTreeMap<String, crate::config::RegisteredLora>>,
    config_path: RwLock<PathBuf>,
    pub always_load_when_idle: bool,
    pub idle_unload_secs: u64,
    pub disable_thinking: bool,
    pub concise_responses: bool,
    pub primary_model_id: String,
    active_primary_override: Mutex<Option<String>>,
    pub primary_port: u16,
    pub cpu_port: u16,
    pub secondary_gpu_port: u16,
    // Per-model semaphores instead of global operation_gate
    model_gates: DashMap<String, Arc<Semaphore>>,
    pub operation_gate: Arc<tokio::sync::Mutex<()>>,
    pub cpu_gate: Arc<tokio::sync::Mutex<()>>,
    http: Client,
    gpu_proc: Mutex<Option<ManagedChild>>,
    secondary_gpu_proc: Mutex<Option<ManagedChild>>,
    cpu_proc: Mutex<Option<ManagedChild>>,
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
    // Cached config snapshot for lock-free reads
    cached_brain_config: ArcSwap<BrainModulesConfig>,
}

struct InferenceGuard<'a>(&'a ModelSupervisor);

impl Drop for InferenceGuard<'_> {
    fn drop(&mut self) {
        self.0.active_inference_count.fetch_sub(1, Ordering::SeqCst);
        *self.0.gaming_last_used_at.lock() = Some(Instant::now());
        self.0.live_active_op.lock().take();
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
            if let Some(ref provider) = override_cfg.provider {
                model.provider = (!provider.trim().is_empty()).then(|| provider.clone());
            }
            if let Some(ref remote_model) = override_cfg.remote_model {
                model.remote_model =
                    (!remote_model.trim().is_empty()).then(|| remote_model.clone());
            }
            if let Some(ref base_url) = override_cfg.base_url {
                model.base_url = (!base_url.trim().is_empty()).then(|| base_url.clone());
            }
            if let Some(ref api_key_env) = override_cfg.api_key_env {
                model.api_key_env = (!api_key_env.trim().is_empty()).then(|| api_key_env.clone());
            }
            if let Some(ref secret_ref) = override_cfg.secret_ref {
                model.secret_ref = (!secret_ref.trim().is_empty()).then(|| secret_ref.clone());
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
            if let Some(ref clip_l_path) = override_cfg.clip_l_path {
                model.clip_l_path = (!clip_l_path.trim().is_empty()).then(|| clip_l_path.clone());
            }
            if let Some(ref lora_dir) = override_cfg.lora_dir {
                model.lora_dir = (!lora_dir.trim().is_empty()).then(|| lora_dir.clone());
            }
            if let Some(ref default_loras) = override_cfg.default_loras {
                model.default_loras = Some(default_loras.clone());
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
            if let Some(ref architecture) = override_cfg.architecture {
                model.architecture =
                    (!architecture.trim().is_empty()).then(|| architecture.clone());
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
        } else if override_cfg.path.is_some() || override_cfg.backend.as_deref() == Some("external") {
            let synthetic_path = override_cfg.path.clone().unwrap_or_else(|| {
                let prov = override_cfg.provider.as_deref().unwrap_or("openai");
                let remote = override_cfg.remote_model.as_deref().unwrap_or(id.as_str());
                format!("external://{prov}/{remote}")
            });
            manifest.models.push(ManifestModel {
                id: id.clone(),
                enabled: override_cfg.enabled.unwrap_or(true),
                backend: override_cfg.backend.clone(),
                provider: override_cfg
                    .provider
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                remote_model: override_cfg
                    .remote_model
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                base_url: override_cfg
                    .base_url
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                api_key_env: override_cfg
                    .api_key_env
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                secret_ref: override_cfg
                    .secret_ref
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                path: synthetic_path,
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
                clip_l_path: override_cfg
                    .clip_l_path
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                lora_dir: override_cfg
                    .lora_dir
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                default_loras: override_cfg.default_loras.clone(),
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
                architecture: override_cfg
                    .architecture
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
                device: None,
                context_limit: None,
                recommended_ctx: override_cfg.recommended_ctx,
                estimated_vram_mib: None,
                estimated_ram_mib: None,
                gpu_layers: override_cfg.gpu_layers,
                kv_in_ram: override_cfg.kv_in_ram,
                kv_cache_type: override_cfg.kv_cache_type.clone(),
                flash_attn: None,
                runner: None,
                launch_args: None,
                long_ctx_args: None,
                missing_components: None,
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
        "llama" | "llama_ocr2" | "external"
    ) {
        bail!(
            "Primary model '{primary_model_id}' must use a chat-capable llama or external backend"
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

#[derive(Debug, Clone, serde::Serialize)]
pub struct DelegationArtifact {
    pub model: String,
    pub kind: String,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
}

#[derive(Debug, Default, Clone)]
struct DelegationExchangeState {
    last_text: Option<String>,
    last_text_model: Option<String>,
    last_image_model: Option<String>,
    last_image_path: Option<PathBuf>,
    last_image_mime: Option<String>,
    last_image_base64: Option<String>,
    last_mask_mime: Option<String>,
    last_mask_base64: Option<String>,
    last_mask_path: Option<PathBuf>,
    last_instances_mime: Option<String>,
    last_instances_base64: Option<String>,
    last_instances_path: Option<PathBuf>,
    last_embeddings: Option<Vec<Vec<f32>>>,
    last_visual_features: Option<Vec<f32>>,
    hop_images_for_caller: Vec<(String, String)>,
    artifacts: Vec<DelegationArtifact>,
}

impl DelegationExchangeState {
    fn record_image(
        &mut self,
        model_id: &str,
        kind: &str,
        path: Option<PathBuf>,
        mime: &str,
        b64: String,
        attach_to_caller: bool,
    ) {
        self.last_image_model = Some(model_id.to_string());
        self.last_image_path = path.clone();
        self.last_image_mime = Some(mime.to_string());
        self.last_image_base64 = Some(b64.clone());
        if attach_to_caller {
            self.hop_images_for_caller.push((mime.to_string(), b64.clone()));
        }
        let persisted = path.is_some();
        let keep_b64 = !persisted || b64.len() <= 44 * 1024 * 1024;
        self.artifacts.push(DelegationArtifact {
            model: model_id.to_string(),
            kind: kind.to_string(),
            path: path
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| format!("ram://{model_id}/{kind}")),
            mime: Some(mime.to_string()),
            b64_json: keep_b64.then_some(b64),
        });
    }

    fn record_mask_or_instances(
        &mut self,
        model_id: &str,
        kind: &str,
        path: Option<PathBuf>,
        mime: &str,
        b64: String,
        is_instances: bool,
    ) {
        if is_instances {
            self.last_instances_path = path.clone();
            self.last_instances_mime = Some(mime.to_string());
            self.last_instances_base64 = Some(b64.clone());
        } else {
            self.last_mask_path = path.clone();
            self.last_mask_mime = Some(mime.to_string());
            self.last_mask_base64 = Some(b64.clone());
        }
        self.hop_images_for_caller.push((mime.to_string(), b64.clone()));
        let persisted = path.is_some();
        self.artifacts.push(DelegationArtifact {
            model: model_id.to_string(),
            kind: kind.to_string(),
            path: path
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| format!("ram://{model_id}/{kind}")),
            mime: Some(mime.to_string()),
            b64_json: (!persisted || b64.len() <= 44 * 1024 * 1024).then_some(b64),
        });
    }
}

fn format_delegation_pass_summary(
    req: &InternalDelegationRequest,
    exchange: &DelegationExchangeState,
) -> String {
    let mut notes = Vec::new();
    if let Some(p) = req.prompt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if p.contains("$prev") || p.contains("{prev}") {
            let from = exchange.last_text_model.as_deref().unwrap_or("prev");
            notes.push(format!("text=$prev(from {from})"));
        } else {
            notes.push(format!("prompt=\"{}\"", sanitize_single_line(p, 60)));
        }
    }
    if let Some(inputs) = req.inputs.as_ref().filter(|v| !v.is_empty()) {
        notes.push(format!("inputs={}", inputs.len()));
    }
    if let Some(imgs) = req.images.as_ref().filter(|v| !v.is_empty()) {
        notes.push(format!("images={}", imgs.len()));
    } else if req.image_base64.is_none()
        && req.image_path.is_none()
        && let Some(ref src) = exchange.last_image_model
    {
        notes.push(format!("image_from={src}"));
    }
    if let Some(w) = req.width
        && let Some(h) = req.height
    {
        notes.push(format!("size={w}x{h}"));
    }
    if notes.is_empty() {
        "auto".to_string()
    } else {
        notes.join(", ")
    }
}

fn placement_log_label(placement: &PlacementTarget) -> String {
    match placement {
        PlacementTarget::PrimaryGpu => "PrimaryGpu".to_string(),
        PlacementTarget::SecondaryGpu {
            partition_budget_mib,
        } => format!("SecondaryGpu(budget={partition_budget_mib}MiB)"),
        PlacementTarget::FastRamSlot => "FastRamSlot(CPU)".to_string(),
        PlacementTarget::ExternalRemote { provider } => format!("ExternalRemote({provider:?})"),
    }
}

fn substitute_prev_placeholder(raw: &str, exchange: &DelegationExchangeState) -> String {
    let text_repl = exchange.last_text.as_deref().unwrap_or("");
    let path_repl = exchange
        .last_image_path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| text_repl.to_string());
    let mask_repl = exchange
        .last_mask_path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| {
            if exchange.last_mask_base64.is_some() {
                "ram://segmentation_mask".to_string()
            } else {
                String::new()
            }
        });
    let trimmed = raw.trim();
    if trimmed == "$prev" || trimmed == "{prev}" {
        return if exchange.last_text.is_some() {
            text_repl.to_string()
        } else {
            path_repl
        };
    }
    if trimmed == "$text" || trimmed == "{text}" {
        return text_repl.to_string();
    }
    if trimmed == "$image" || trimmed == "{image}" {
        return path_repl;
    }
    if trimmed == "$mask" || trimmed == "{mask}" {
        return mask_repl;
    }
    raw.replace("$prev", text_repl)
        .replace("{prev}", text_repl)
        .replace("$text", text_repl)
        .replace("{text}", text_repl)
}

fn cosine_similarity_slice(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|y| y * y).sum::<f32>().sqrt();
    if na > 0.0 && nb > 0.0 {
        ((dot / (na * nb)) * 10_000.0).round() / 10_000.0
    } else {
        0.0
    }
}

fn summarize_embeddings_for_brain(res: &Value) -> String {
    let vectors: Vec<Vec<f32>> = res
        .get("embeddings")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|row| {
                    row.as_array()
                        .map(|nums| {
                            nums.iter()
                                .filter_map(|v| v.as_f64().map(|n| n as f32))
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default();

    let mut pairwise = Vec::new();
    if (2..=8).contains(&vectors.len()) {
        for i in 0..vectors.len() {
            for j in (i + 1)..vectors.len() {
                pairwise.push(json!({
                    "pair": [i, j],
                    "cosine": cosine_similarity_slice(&vectors[i], &vectors[j]),
                }));
            }
        }
    }
    let preview: Vec<Vec<f32>> = vectors
        .iter()
        .take(4)
        .map(|v| v.iter().take(8).copied().collect())
        .collect();
    json!({
        "model": res.get("model"),
        "dimensions": res.get("dimensions"),
        "task_type": res.get("task_type"),
        "count": vectors.len(),
        "pairwise_cosine": pairwise,
        "preview_first_8_dims": preview,
    })
    .to_string()
}

fn summarize_features_for_brain(res: &Value, prev_features: Option<&[f32]>) -> (String, Option<Vec<f32>>) {
    let mut summary = res.clone();
    let mut extracted_vec: Option<Vec<f32>> = None;
    if let Some(obj) = summary.as_object_mut() {
        if let Some(feats) = obj.remove("features").and_then(|v| v.as_array().cloned()) {
            let full: Vec<f32> = feats
                .iter()
                .filter_map(|v| v.as_f64().map(|n| n as f32))
                .collect();
            if let Some(prev) = prev_features
                && !prev.is_empty()
                && prev.len() == full.len()
            {
                obj.insert(
                    "cosine_vs_previous_image".to_string(),
                    json!(cosine_similarity_slice(prev, &full)),
                );
            }
            let preview: Vec<Value> = feats.into_iter().take(8).collect();
            obj.insert("features_preview_8".to_string(), json!(preview));
            if !full.is_empty() {
                extracted_vec = Some(full);
            }
        }
        if let Some(patches) = obj.remove("patches").and_then(|v| v.as_array().map(|a| a.len())) {
            obj.insert("patches_extracted".to_string(), json!(patches));
        }
        if let Some(saliency) = obj.remove("patch_saliency").and_then(|v| v.as_array().cloned()) {
            let mut indexed: Vec<(usize, f64)> = saliency
                .iter()
                .enumerate()
                .filter_map(|(i, v)| v.as_f64().map(|s| (i, s)))
                .collect();
            indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top: Vec<Value> = indexed
                .into_iter()
                .take(5)
                .map(|(i, s)| json!({"patch": i, "saliency": s}))
                .collect();
            obj.insert("top_salient_patches".to_string(), json!(top));
        }
    }
    (summary.to_string(), extracted_vec)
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

        let (debug_tx, _) = broadcast::channel(4096);
        let mut live_sys = System::new();
        live_sys.refresh_memory();
        live_sys.refresh_cpu_usage();
        live_sys.refresh_processes_specifics(
            ProcessesToUpdate::All,
            true,
            sysinfo::ProcessRefreshKind::new().with_memory().with_cpu(),
        );

        let data_dir = if config.data_dir.is_absolute() {
            config.data_dir.clone()
        } else {
            root_dir.join(&config.data_dir)
        };
        let soul_memory_path = data_dir.join("soul_memory.json");
        let storage_config = StorageConfig {
            save_media_to_disk: config.storage.save_media_to_disk,
            ram_scratch_dir: config.storage.ram_scratch_dir.as_ref().map(|p| {
                if p.is_absolute() {
                    p.clone()
                } else {
                    root_dir.join(p)
                }
            }),
        };
        let logger = if config.log.enabled {
            Some(match crate::logging::current_process_logger() {
                Some(proc_log) => proc_log,
                None => AiecoLogger::open(config.log.clone(), false, false)?,
            })
        } else {
            None
        };

        Ok(Arc::new(Self {
            dynamic_models: RwLock::new(manifest.models.clone()),
            model_index: {
                let mut idx = HashMap::new();
                for model in &manifest.models {
                    if model.enabled {
                        idx.insert(model.id.clone(), model.clone());
                    }
                }
                RwLock::new(idx)
            },
            dynamic_loras: RwLock::new(config.loras.clone()),
            config_path: RwLock::new(root_dir.join("config/config.json")),
            root_dir,
            manifest,
            hardware,
            single_model_mode,
            data_dir,
            brain_config: RwLock::new(config.brain.clone()),
            log_config: RwLock::new(config.log.clone()),
            storage_config: RwLock::new(storage_config),
            logger: RwLock::new(logger),
            soul_path: RwLock::new(config.soul_path.clone()),
            soul_memory_path,
            secrets_file: config.secrets_file.clone(),
            external_providers: RwLock::new(config.external_providers.clone()),
            always_load_when_idle,
            idle_unload_secs,
            disable_thinking,
            concise_responses,
            primary_model_id,
            active_primary_override: Mutex::new(None),
            primary_port: 18081,
            cpu_port: 18082,
            secondary_gpu_port: 18083,
            model_gates: DashMap::new(),
            operation_gate: Arc::new(tokio::sync::Mutex::new(())),
            cpu_gate: Arc::new(tokio::sync::Mutex::new(())),
            http: Client::builder()
                .tcp_nodelay(true)
                .pool_max_idle_per_host(8)
                .pool_idle_timeout(Duration::from_secs(90))
                .connect_timeout(Duration::from_secs(10))
                .build()?,
            gpu_proc: Mutex::new(None),
            secondary_gpu_proc: Mutex::new(None),
            cpu_proc: Mutex::new(None),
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
            cached_brain_config: ArcSwap::from_pointee(config.brain.clone()),
        }))
    }

    pub fn configured_primary_model_id(&self) -> String {
        self.primary_model_id.clone()
    }

    pub fn primary_model_id(&self) -> String {
        let guard = self.active_primary_override.lock();
        guard.clone().unwrap_or_else(|| self.primary_model_id.clone())
    }

    /// Promotes any available chat-capable model named in a request to act as the
    /// active primary model until the engine unloads on idle or switches again.
    pub fn activate_request_primary(&self, model_id: &str) {
        let Some(model) = self.find_available_runtime_model(model_id) else {
            return;
        };
        let is_chat_capable = matches!(
            model.backend.as_deref().unwrap_or("llama"),
            "llama" | "llama_ocr2" | "external"
        ) && model.supports("chat");
        if !is_chat_capable {
            return;
        }
        let next = (model.id != self.primary_model_id).then(|| model.id.clone());
        let mut guard = self.active_primary_override.lock();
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
            provider: model.provider.clone(),
            remote_model: model.remote_model.clone(),
            base_url: model.base_url.clone(),
            api_key_env: model.api_key_env.clone(),
            secret_ref: None,
            path: model.path.clone(),
            mmproj_path: model.mmproj_path.clone(),
            vae_path: model.vae_path.clone(),
            clip_l_path: model.clip_l_path.clone(),
            lora_dir: model.lora_dir.clone(),
            default_loras: model.default_loras.clone(),
            encoder_model_id: model.encoder_model_id.clone(),
            prompt_model_id: model.prompt_model_id.clone(),
            purpose: model.purpose.clone(),
            size_mib: (size_mib > 0.0).then_some(size_mib),
            mmproj_size_mib: (mmproj_size_mib > 0.0).then_some(mmproj_size_mib),
            tier: Some(model.tier.clone()),
            capabilities: model.capabilities.clone(),
            architecture: model.architecture.clone(),
            recommended_ctx: model.recommended_ctx,
            gpu_layers: model.gpu_layers,
            kv_in_ram: model.kv_in_ram,
            kv_cache_type: model.kv_cache_type.clone(),
            set_as_primary: set_as_primary.then_some(true),
        })
    }

    pub fn brain_config(&self) -> BrainModulesConfig {
        (*self.cached_brain_config.load()).as_ref().clone()
    }

    pub fn reload_brain_config(&self, config_path: &Path) -> Result<BrainModulesConfig> {
        let mut cfg = EngineConfig::load_existing_or_default(config_path)?;
        cfg.resolve_paths(&self.root_dir);
        *self.config_path.write() = config_path.to_path_buf();
        if let Ok((next_manifest, _)) = load_effective_manifest(&self.root_dir, &cfg) {
            let models = next_manifest.models;
            // Update model index for O(1) lookups
            let mut index = self.model_index.write();
            index.clear();
            for model in &models {
                if model.enabled {
                    index.insert(model.id.clone(), model.clone());
                }
            }
            *self.dynamic_models.write() = models;
        }
        *self.dynamic_loras.write() = cfg.loras.clone();
        *self.brain_config.write() = cfg.brain.clone();
        // Invalidate cached config
        self.cached_brain_config.store(Arc::new(cfg.brain.clone()));
        *self.soul_path.write() = cfg.soul_path.clone();
        *self.external_providers.write() = cfg.external_providers.clone();
        *self.storage_config.write() = cfg.storage.clone();
        self.apply_log_config(&cfg.log)?;
        self.emit_live_event("CONFIG", None, "Reloaded brain module config from disk");
        self.log_event(
            LogLevel::Info,
            "config",
            &format!(
                "Reloaded config (brain={}, soul={}, log_enabled={}, log_level={})",
                cfg.brain.enabled, cfg.brain.soul, cfg.log.enabled, cfg.log.level
            ),
        );
        Ok(cfg.brain)
    }

    pub fn active_logger(&self) -> Option<Arc<AiecoLogger>> {
        self.logger
            .read()
            .as_ref()
            .and_then(|g| Some(g.clone()))
            .filter(|l| l.is_enabled())
    }

    pub fn set_logger(&self, logger: Option<Arc<AiecoLogger>>) {
        *self.logger.write() = logger;
    }

    pub fn log_config(&self) -> LogConfig {
        (*self.log_config.read()).clone()
    }

    pub fn storage_config(&self) -> StorageConfig {
        (*self.storage_config.read()).clone()
    }

    pub fn save_media_to_disk(&self) -> bool {
        (*self.storage_config.read()).save_media_to_disk
    }

    pub fn ram_scratch_dir(&self, subdir: &str) -> PathBuf {
        let base = self
            .storage_config
            .read();
        let base = base.ram_scratch_dir.clone().unwrap_or_else(|| {
            let shm = Path::new("/dev/shm");
            if shm.is_dir() {
                shm.join("aiecosystem")
            } else {
                std::env::temp_dir().join("aiecosystem")
            }
        });
        base.join(subdir)
    }

    pub fn media_output_dir(&self, subdir: &str) -> PathBuf {
        if self.save_media_to_disk() {
            self.data_dir.join(subdir)
        } else {
            self.ram_scratch_dir(subdir)
        }
    }

    pub fn is_log_loaded(&self) -> bool {
        self.active_logger().is_some()
    }

    pub fn apply_log_config(&self, next: &LogConfig) -> Result<()> {
        *self.log_config.write() = next.clone();
        if crate::logging::has_process_logger() {
            let reloaded = crate::logging::reload_process_logger(next)?;
            *self.logger.write() = reloaded;
            return Ok(());
        }
        if !next.enabled {
            if let Some(old) = self.logger.write().take() {
                old.close();
            }
            return Ok(());
        }
        let mut guard = self.logger.write();
        if let Some(existing) = guard.as_ref() {
            existing.update_config(next.clone())?;
        } else {
            *guard = Some(AiecoLogger::open(next.clone(), false, false)?);
        }
        Ok(())
    }

    pub fn log_snapshot_json(&self, max_lines: usize) -> Result<Value> {
        let cfg = self.log_config();
        let loaded = self.is_log_loaded();
        let path = cfg.log_file_path();
        let lines = if cfg.enabled {
            crate::logging::read_recent_logs(&cfg, max_lines)?
        } else {
            Vec::new()
        };
        let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let levels: Vec<Value> = LogLevel::ALL
            .iter()
            .map(|l| {
                json!({
                    "num": l.level_num(),
                    "name": l.as_str(),
                    "description": l.description(),
                })
            })
            .collect();
        Ok(json!({
            "enabled": cfg.enabled,
            "loaded": loaded,
            "level": cfg.level,
            "level_num": cfg.level.level_num(),
            "console": cfg.console,
            "dir": cfg.dir,
            "file": path,
            "exists": path.is_file(),
            "size_bytes": size_bytes,
            "max_size_mib": cfg.max_size_mib,
            "max_files": cfg.max_files,
            "levels": levels,
            "lines": lines,
        }))
    }

    pub fn clear_logs(&self) -> Result<()> {
        crate::logging::clear_logs(&self.log_config())
    }

    pub fn update_log_settings(&self, config_path: &Path, body: &Value) -> Result<Value> {
        let mut next = self.log_config();
        let persist = body
            .get("persist")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if let Some(enabled) = body.get("enabled").and_then(Value::as_bool) {
            next.enabled = enabled;
        }
        if let Some(console) = body.get("console").and_then(Value::as_bool) {
            next.console = console;
        }
        if let Some(lvl_val) = body.get("level") {
            let parsed = match lvl_val {
                Value::String(s) => LogLevel::parse(s),
                Value::Number(n) => n
                    .as_u64()
                    .and_then(|v| u8::try_from(v).ok())
                    .and_then(LogLevel::from_u8),
                _ => None,
            }
            .context("Invalid 'level': expected 1..=5 or error|warn|info|debug|trace")?;
            next.level = parsed;
        }
        self.apply_log_config(&next)?;
        if persist {
            let mut disk_cfg = EngineConfig::load_existing_or_default(config_path)?;
            disk_cfg.log.enabled = next.enabled;
            disk_cfg.log.level = next.level;
            disk_cfg.log.console = next.console;
            disk_cfg.save(config_path)?;
        }
        self.log_event(
            LogLevel::Info,
            "config",
            &format!(
                "Updated log settings (enabled={}, level={}, console={})",
                next.enabled, next.level, next.console
            ),
        );
        self.log_snapshot_json(50)
    }

    #[inline]
    pub fn log_event(&self, level: LogLevel, target: &str, msg: &str) {
        if let Some(logger) = self.active_logger()
            && logger.is_level_enabled(level)
        {
            logger.write_line(level, target, msg);
        }
    }

    pub fn soul_enabled(&self) -> bool {
        let cfg = self.brain_config();
        cfg.enabled && cfg.soul
    }

    pub fn resolved_soul_path(&self) -> PathBuf {
        let configured = self.soul_path.read().clone();
        resolve_soul_path(&self.root_dir, &configured)
    }

    pub fn read_soul(&self) -> String {
        let configured = self.soul_path.read().clone();
        read_soul_markdown(&self.root_dir, &configured)
    }

    pub fn write_soul(&self, content: &str) -> Result<PathBuf> {
        let configured = self.soul_path.read().clone();
        let written = write_soul_markdown(&self.root_dir, &configured, content)?;
        self.emit_live_event(
            "SOUL",
            None,
            format!("Updated SOUL.md ({} bytes)", content.len()),
        );
        Ok(written)
    }

    pub fn soul_memories(&self) -> Vec<SoulMemoryEntry> {
        load_soul_memories(&self.soul_memory_path)
    }

    pub fn remember_soul_note(
        &self,
        kind: &str,
        model_id: &str,
        note: &str,
    ) -> Result<Option<SoulMemoryEntry>> {
        let saved = append_soul_memory(&self.soul_memory_path, kind, model_id, note)?;
        if let Some(ref entry) = saved {
            self.emit_live_event(
                "SOUL_MEM",
                Some(model_id),
                format!("Remembered ({}) {}", entry.kind, entry.note),
            );
        }
        Ok(saved)
    }

    pub fn clear_soul_memory(&self) -> Result<()> {
        clear_soul_memories(&self.soul_memory_path)?;
        self.emit_live_event("SOUL_MEM", None, "Cleared episodic soul memory");
        Ok(())
    }

    pub fn build_self_state_summary(&self, active_model_id: &str) -> String {
        let active_model = self.find_available_runtime_model(active_model_id);
        let active_caps = active_model
            .as_ref()
            .and_then(|m| m.capabilities.as_deref())
            .map(|c| c.join(", "))
            .unwrap_or_else(|| "chat".to_string());
        let active_backend = active_model
            .as_ref()
            .and_then(|m| m.backend.as_deref())
            .unwrap_or("llama");

        let gpu_line = if let Some(gpu) = self.hardware.gpus.first() {
            let free_mib = current_free_vram_mib().unwrap_or(gpu.vram_free_mib);
            format!(
                "{} ({} / {} MiB VRAM free)",
                gpu.name, free_mib, gpu.vram_total_mib
            )
        } else {
            "CPU/RAM only (no discrete GPU detected)".to_string()
        };
        let gaming_now = *self.gaming_active.lock();
        let on_ac = *self.on_ac_power.lock();
        let available: Vec<String> = self
            .available_runtime_models()
            .into_iter()
            .filter(|m| {
                let caps = m.capabilities.as_deref().unwrap_or(&[]);
                !(caps.len() == 1 && matches!(caps[0].as_str(), "text_encoder" | "vae"))
            })
            .map(|m| m.id)
            .collect();
        let lora_count = self
            .all_available_loras_json()
            .as_array()
            .map_or(0, Vec::len);
        let cfg = self.brain_config();

        [
            format!("Active Voice: {active_model_id} (backend={active_backend}, caps=[{active_caps}])"),
            format!(
                "Hardware: {gpu_line} | RAM={} MiB | Power={} | Gaming={}",
                self.hardware.ram_total_mib,
                if on_ac { "AC" } else { "Battery" },
                if gaming_now { "ACTIVE" } else { "idle" }
            ),
            format!(
                "Self-State: primary={} | coupled_brain={} | peers={} ({}) | loras={lora_count}",
                self.primary_model_id(),
                cfg.enabled && cfg.internal_brain,
                available.len(),
                available.join(", "),
            ),
        ]
        .join("\n")
    }

    pub fn build_soul_prompt_block(&self, active_model_id: &str) -> String {
        let soul_md = self.read_soul();
        let self_state = self.build_self_state_summary(active_model_id);
        let memories = self.soul_memories();
        build_soul_system_block(&soul_md, &self_state, &memories)
    }

    pub fn soul_snapshot_json(&self) -> Value {
        let primary = self.primary_model_id();
        json!({
            "enabled": self.soul_enabled(),
            "soul_path": self.resolved_soul_path(),
            "memory_path": self.soul_memory_path,
            "soul_md": self.read_soul(),
            "self_state": self.build_self_state_summary(&primary),
            "memories": self.soul_memories(),
        })
    }

    fn process_soul_memories_in_response(&self, model_id: &str, body: &mut Value) {
        let Some(raw) = body
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .map(str::to_string)
        else {
            return;
        };
        let (cleaned, notes) = parse_and_strip_soul_memories(&raw);
        if notes.is_empty() {
            return;
        }
        if let Some(obj) = body
            .pointer_mut("/choices/0/message")
            .and_then(Value::as_object_mut)
        {
            obj.insert("content".to_string(), json!(cleaned));
        }
        let mut added = Vec::new();
        for (kind, note) in notes {
            match self.remember_soul_note(&kind, model_id, &note) {
                Ok(Some(entry)) => {
                    self.log_event(
                        LogLevel::Debug,
                        "soul",
                        &format!("memory <- {model_id}: ({}) {}", entry.kind, entry.note),
                    );
                    added.push(entry);
                }
                Ok(None) => {}
                Err(err) => {
                    tracing::warn!("Failed to persist soul memory from '{model_id}': {err}");
                }
            }
        }
        if !added.is_empty()
            && let Some(obj) = body.as_object_mut()
        {
            obj.insert("aieco_soul_memories_added".to_string(), json!(added));
        }
    }

    pub fn resolve_external_kind(&self, model: &ManifestModel) -> ExternalProviderKind {
        let prov_name = model.provider.as_deref().unwrap_or("openai");
        let prov_map = self.external_providers.read();
        prov_map.get(prov_name).map(|c| c.kind)
            .unwrap_or_else(|| ExternalProviderKind::from_str_name(prov_name).unwrap_or(ExternalProviderKind::CustomOpenAi))
    }

    pub fn resolve_external_spec(&self, model: &ManifestModel) -> Result<ExternalEndpointSpec> {
        if !model.is_external() {
            bail!("Model '{}' does not use backend='external'", model.id);
        }
        let prov_name = model
            .provider
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .with_context(|| format!("External model '{}' has no 'provider' set", model.id))?;
        let prov_map = self.external_providers.read();
        let prov_cfg = prov_map.get(prov_name);
        let kind = prov_cfg
            .map(|c| c.kind)
            .or_else(|| ExternalProviderKind::from_str_name(prov_name))
            .with_context(|| format!("Unknown external provider '{prov_name}' for '{}'", model.id))?;
        let base_url = model
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| prov_cfg.and_then(|c| c.base_url.as_deref()).filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| kind.default_base_url())
            .to_string();
        let remote_model = model
            .remote_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                model
                    .path
                    .strip_prefix("external://")
                    .and_then(|rest| rest.split_once('/').map(|(_, rm)| rm))
                    .filter(|s| !s.trim().is_empty())
            })
            .with_context(|| format!("External model '{}' has no 'remote_model' set", model.id))?
            .to_string();
        let api_key_env = model
            .api_key_env
            .as_deref()
            .or_else(|| prov_cfg.and_then(|c| c.api_key_env.as_deref()));
        let secret_ref = model
            .secret_ref
            .as_deref()
            .or_else(|| prov_cfg.and_then(|c| c.secret_ref.as_deref()));
        let store = SecretStore::load(&self.secrets_file).unwrap_or_default();
        let (api_key, _) = store
            .resolve_api_key(
                &model.id,
                prov_name,
                api_key_env,
                secret_ref,
                kind.default_env_var(),
            )
            .with_context(|| {
                format!(
                    "No API key configured for external model '{}' (set {} or register key into secrets.json)",
                    model.id,
                    api_key_env.unwrap_or_else(|| kind.default_env_var())
                )
            })?;
        let headers = prov_cfg.map(|c| c.headers.clone()).unwrap_or_default();
        let timeout_secs = prov_cfg.and_then(|c| c.timeout_secs).unwrap_or(120);
        drop(prov_map);
        Ok(ExternalEndpointSpec {
            kind,
            provider_name: prov_name.to_string(),
            local_model_id: model.id.clone(),
            remote_model,
            base_url,
            api_key,
            headers,
            timeout_secs,
        })
    }

    /// Checks whether the modular Brain capability required by `model` is enabled in `config.json`.
    pub fn is_module_enabled_for(&self, model: &ManifestModel) -> bool {
        let brain_cfg = self.brain_config();
        if !brain_cfg.enabled {
            return false;
        }
        if model.is_external() && !brain_cfg.external {
            return false;
        }
        let backend = model.backend.as_deref().unwrap_or("llama");
        if model.supports("embeddings") {
            return brain_cfg.embeddings;
        }
        if model.supports("image_generation") {
            return brain_cfg.image_generation;
        }
        if model.supports("image_upscale") || model.supports("upscale") {
            return brain_cfg.upscale;
        }
        if model.supports("segmentation") {
            return brain_cfg.segmentation;
        }
        if model.supports("visual_features") {
            return brain_cfg.visual_features;
        }
        if backend == "llama_ocr2" || (model.supports("ocr") && !model.supports("chat")) {
            return brain_cfg.ocr;
        }
        if model.supports("chat") {
            return brain_cfg.chat;
        }
        true
    }

    pub fn is_model_enabled(&self, model: &ManifestModel) -> bool {
        model.enabled && self.is_module_enabled_for(model)
    }

    pub fn set_config_path(&self, config_path: &Path) {
        *self.config_path.write() = config_path.to_path_buf();
    }

    pub fn config_path_snapshot(&self) -> PathBuf {
        self.config_path.read().clone()
    }

    pub fn runtime_models_snapshot(&self) -> Vec<ManifestModel> {
        self.dynamic_models.read().clone()
    }

    pub fn find_runtime_model(&self, id: &str) -> Option<ManifestModel> {
        self.model_index.read().get(id).cloned()
    }

    pub fn available_runtime_models(&self) -> Vec<ManifestModel> {
        self.model_index
            .read()
            .values()
            .filter(|m| self.model_is_available(m))
            .cloned()
            .collect()
    }

    pub fn find_available_runtime_model(&self, id: &str) -> Option<ManifestModel> {
        self.model_index
            .read()
            .get(id)
            .filter(|m| self.model_is_available(m))
            .cloned()
    }

    pub fn find_model(&self, id: &str) -> Option<&ManifestModel> {
        self.manifest
            .models
            .iter()
            .find(|model| model.id == id && model.enabled)
    }

    pub fn model_assets_exist(&self, model: &ManifestModel) -> bool {
        if model.is_external() {
            return model
                .remote_model
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
                || model.path.starts_with("external://");
        }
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
            || model
                .clip_l_path
                .as_deref()
                .is_some_and(|path| !self.resolve_rel_path(path).is_file())
            || model
                .lora_dir
                .as_deref()
                .is_some_and(|path| !self.resolve_rel_path(path).is_dir())
        {
            return false;
        }
        if let (Some(lora_dir), Some(default_loras)) =
            (model.lora_dir.as_deref(), model.default_loras.as_deref())
        {
            let dir_path = self.resolve_rel_path(lora_dir);
            for tag in default_loras {
                let stem = tag.split(':').next().unwrap_or("").trim();
                if !stem.is_empty() {
                    let has_file = ["safetensors", "gguf", "pt", "bin"]
                        .iter()
                        .any(|ext| dir_path.join(format!("{stem}.{ext}")).is_file());
                    if !has_file {
                        return false;
                    }
                }
            }
        }
        if model.backend.as_deref() == Some("stable_diffusion")
            && model.supports("image_generation")
            && (model.vae_path.is_none() || model.encoder_model_id.is_none())
        {
            return false;
        }
        if matches!(
            model.architecture.as_deref(),
            Some("flux_kontext" | "kontext" | "flux1_kontext" | "flux1" | "flux")
        ) && model.clip_l_path.is_none()
        {
            return false;
        }
        if let Some(encoder_id) = model.encoder_model_id.as_deref() {
            let Some(encoder) = self.find_runtime_model(encoder_id) else {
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
        self.is_model_enabled(model)
            && self.model_assets_exist(model)
            && self.runtime_backend_ready(model)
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
        let runtime_models = self.runtime_models_snapshot();
        let Some(model) = runtime_models.iter().find(|model| model.id == id) else {
            return format!("Unknown model id '{id}'");
        };
        if !model.enabled {
            return format!("Model '{id}' is disabled in configuration");
        }
        if !self.is_module_enabled_for(model) {
            return if model.is_external() {
                format!("External model '{id}' is disabled via brain.external = false")
            } else {
                format!("Model '{id}' is disabled via brain module configuration")
            };
        }
        if !self.model_assets_exist(model) {
            return format!("Model '{id}' is unavailable because required model files are missing");
        }
        if !self.runtime_backend_ready(model) {
            if model.is_external() {
                return self
                    .resolve_external_spec(model)
                    .err()
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| format!("External model '{id}' credentials are not ready"));
            }
            return format!(
                "Model '{id}' is unavailable because backend '{}' runtime is not ready",
                model.backend.as_deref().unwrap_or("llama")
            );
        }
        format!("Model '{id}' is unavailable")
    }

    pub fn default_model_for_capability(&self, capability: &str) -> Result<String> {
        if let Some(primary) = self.find_available_runtime_model(&self.primary_model_id)
            && primary.supports(capability)
        {
            return Ok(primary.id.clone());
        }
        let runtime_avail = self.available_runtime_models();
        if let Some(model) = runtime_avail.iter().find(|model| model.supports(capability)) {
            return Ok(model.id.clone());
        }
        let all_models = self.runtime_models_snapshot();
        let matching = all_models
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
            "external" => {
                self.brain_config().external && self.resolve_external_spec(model).is_ok()
            }
            _ => false,
        }
    }

    /// Intelligent hardware placement decision for a model:
    /// - `ExternalRemote`: External API provider model (0 MiB VRAM/RAM, non-blocking).
    /// - `FastRamSlot` (`cpu_port = 18082`): CPU/mini models or automatic RAM offload (0 MiB VRAM).
    /// - `PrimaryGpu` (`primary_port = 18081`): Primary model or when GPU primary slot is free.
    /// - `SecondaryGpu` (`secondary_gpu_port = 18083`): 2nd GPU VRAM partition when free VRAM suffices.
    pub fn plan_model_placement_with_vram(
        &self,
        model: &ManifestModel,
        live_free_vram_mib: Option<u64>,
        gaming_now: bool,
    ) -> PlacementTarget {
        if model.is_external() {
            return PlacementTarget::ExternalRemote {
                provider: self.resolve_external_kind(model),
            };
        }
        if model.device.as_deref() == Some("cpu")
            || model.gpu_layers == Some(0)
            || model.supports("embeddings")
        {
            return PlacementTarget::FastRamSlot;
        }

        let gpu_loaded_id = self
            .gpu_proc
            .lock()
            .as_ref()
            .map(|p| p.model_id.clone());
        let primary_id = self.primary_model_id();

        if gpu_loaded_id.is_none() || gpu_loaded_id.as_deref() == Some(model.id.as_str()) || model.id == primary_id {
            return PlacementTarget::PrimaryGpu;
        }

        // Another model is already loaded in PrimaryGpu. Check if we can partition remaining GPU VRAM
        // (reserving 512 MiB CUDA/display headroom); otherwise offload cleanly to FastRamSlot.
        if gaming_now || self.single_model_mode || self.hardware.gpus.is_empty() {
            return PlacementTarget::FastRamSlot;
        }

        let partition_budget = live_free_vram_mib.unwrap_or(0).saturating_sub(512);
        if partition_budget >= 1024 {
            PlacementTarget::SecondaryGpu { partition_budget_mib: partition_budget }
        } else {
            PlacementTarget::FastRamSlot
        }
    }

    fn is_slot_running(slot: &Mutex<Option<ManagedChild>>, model_id: &str) -> bool {
        let mut guard = slot.lock();
        if let Some(ref mut running) = *guard
            && running.model_id == model_id
            && matches!(running.child.try_wait(), Ok(None))
            && is_local_port_alive(running.port)
        {
            return true;
        }
        false
    }

    /// Loads `model_id` into the dedicated Fast RAM slot (`cpu_port = 18082`, `-dev none -ngl 0`)
    /// without touching or evicting `gpu_proc`.
    pub fn ensure_cpu_model(&self, model_id: &str) -> Result<()> {
        if Self::is_slot_running(&self.cpu_proc, model_id) {
            return Ok(());
        }
        let model = self
            .find_available_runtime_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?;
        self.unload_cpu_model();
        std::thread::sleep(Duration::from_millis(80));
        if is_local_port_alive(self.cpu_port) {
            bail!(
                "Cannot start Fast RAM slot for '{model_id}': port {} is already in use by another process",
                self.cpu_port
            );
        }
        let (child, ctx, ngl, nkvo, cpu_only) =
            self.spawn_llama_on_port(&model, self.cpu_port, false, Some(0), true)?;
        *self.cpu_proc.lock() = Some(child);
        tracing::info!(
            "Loaded RAM-resident model '{}' on port {} (ctx={ctx}, ngl={ngl}, kv_ram={nkvo}, cpu_only={cpu_only})",
            model.id,
            self.cpu_port
        );
        self.emit_live_event(
            "LOAD_RAM",
            Some(&model.id),
            format!("port={} ctx={ctx} cpu_only=true (GPU preserved)", self.cpu_port),
        );
        Ok(())
    }

    /// Loads `model_id` into the 2nd GPU VRAM partition (`secondary_gpu_port = 18083`)
    /// with `-ngl` scaled to `partition_budget_mib`, preserving `gpu_proc` on `primary_port`.
    pub fn ensure_secondary_gpu_model(&self, model_id: &str, partition_budget_mib: u64) -> Result<()> {
        if Self::is_slot_running(&self.secondary_gpu_proc, model_id) {
            return Ok(());
        }
        let model = self
            .find_available_runtime_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?;
        self.unload_secondary_gpu_model();
        std::thread::sleep(Duration::from_millis(80));
        if is_local_port_alive(self.secondary_gpu_port) {
            bail!(
                "Cannot start 2nd GPU partition for '{model_id}': port {} is already in use by another process",
                self.secondary_gpu_port
            );
        }
        let (child, ctx, ngl, nkvo, cpu_only) = self.spawn_llama_on_port(
            &model,
            self.secondary_gpu_port,
            false,
            Some(partition_budget_mib),
            false,
        )?;
        *self.secondary_gpu_proc.lock() = Some(child);
        tracing::info!(
            "Loaded 2nd GPU-partition model '{}' on port {} (budget={}MiB, ctx={ctx}, ngl={ngl}, kv_ram={nkvo}, cpu_only={cpu_only})",
            model.id,
            self.secondary_gpu_port,
            partition_budget_mib
        );
        self.emit_live_event(
            "LOAD_GPU2",
            Some(&model.id),
            format!("port={} budget={}MiB ngl={ngl}", self.secondary_gpu_port, partition_budget_mib),
        );
        Ok(())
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
        if self
            .find_available_runtime_model(model_id)
            .as_ref()
            .is_some_and(ManifestModel::is_external)
        {
            return Ok(());
        }
        *self.gaming_last_used_at.lock() = Some(Instant::now());
        let mut gaming_now = *self.gaming_active.lock();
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
                *self.gaming_active.lock() = false;
                *self.gaming_reason.lock() = None;
                *self.gaming_ended_at.lock() = None;
                gaming_now = false;
            }
        }

        let target_id = model_id.to_string();

        if !force_cpu_only {
            let mut guard = self.gpu_proc.lock();
            if let Some(ref mut running) = *guard
                && running.model_id == target_id
                && matches!(running.child.try_wait(), Ok(None))
                && is_local_port_alive(running.port)
            {
                return Ok(());
            }
        }

        if !force_cpu_only
            && self.gpu_proc.lock().is_none()
            && is_local_port_alive(self.primary_port)
        {
            if target_id == self.primary_model_id() {
                *self.attached_external_gpu.lock() = true;
                return Ok(());
            }
            bail!(
                "Cannot swap GPU model to '{target_id}' while background 'aieco serve' owns port {}. Stop 'aieco serve' first to swap models.",
                self.primary_port
            );
        }

        let model = self
            .find_available_runtime_model(&target_id)
            .with_context(|| self.explain_unavailable_model(&target_id))?;

        // Evict previous GPU models before measuring live free VRAM so swapped models don't collide on CUDA memory.
        self.unload_gpu_slots();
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
        *self.gpu_proc.lock() = Some(child);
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
            model.lora_dir.as_deref(),
            model.default_loras.as_deref().map(|v| &v[..]),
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

    fn unload_slot(slot: &Mutex<Option<ManagedChild>>, label: &str) {
        let mut guard = slot.lock();
        if let Some(mut proc) = guard.take() {
            let _ = proc.child.kill();
            let _ = proc.child.wait();
            tracing::info!("Unloaded {label} model '{}' (port {})", proc.model_id, proc.port);
        }
    }

    pub fn unload_cpu_model(&self) {
        Self::unload_slot(&self.cpu_proc, "RAM");
    }

    pub fn unload_secondary_gpu_model(&self) {
        Self::unload_slot(&self.secondary_gpu_proc, "GPU2");
    }

    pub fn unload_gpu_model(&self) {
        let mut guard = self.gpu_proc.lock();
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
        *self.attached_external_gpu.lock() = false;
        *self.gaming_last_used_at.lock() = None;
    }

    pub fn unload_gpu_slots(&self) {
        self.unload_gpu_model();
        self.unload_secondary_gpu_model();
    }

    pub fn unload_to_idle(&self) {
        self.unload_gpu_slots();
        self.unload_cpu_model();
        *self.active_primary_override.lock() = None;
    }

    pub fn shutdown_all(&self) {
        self.unload_to_idle();
    }

    fn collect_known_pids(&self) -> HashSet<u32> {
        let mut own_pids = HashSet::new();
        own_pids.insert(std::process::id());
        for slot in [&self.gpu_proc, &self.secondary_gpu_proc, &self.cpu_proc] {
            if let Some(ref p) = *slot.lock() {
                own_pids.insert(p.child.id());
            }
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

    fn reap_dead_slot(slot: &Mutex<Option<ManagedChild>>, label: &str) -> Option<String> {
        let mut guard = slot.lock();
        if let Some(ref mut proc) = *guard {
            match proc.child.try_wait() {
                Ok(None) => return Some(proc.model_id.clone()),
                Ok(Some(exit_status)) => {
                    let id = proc.model_id.clone();
                    guard.take();
                    tracing::warn!("Reaped exited {label} llama-server for '{id}' ({exit_status})");
                    return None;
                }
                Err(_) => return Some(proc.model_id.clone()),
            }
        }
        None
    }

    fn reap_dead_gpu_proc(&self) -> Option<String> {
        let alive = Self::reap_dead_slot(&self.gpu_proc, "GPU1");
        if alive.is_none() {
            *self.gaming_last_used_at.lock() = None;
            *self.active_primary_override.lock() = None;
        }
        alive
    }

    fn should_idle_unload_now(&self) -> Option<u64> {
        let has_loaded = self.reap_dead_gpu_proc().is_some()
            || Self::reap_dead_slot(&self.secondary_gpu_proc, "GPU2").is_some()
            || Self::reap_dead_slot(&self.cpu_proc, "RAM").is_some();
        let active = self.active_inference_count.load(Ordering::SeqCst);
        let elapsed = self
            .gaming_last_used_at
            .lock()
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

        let was_gaming = *self.gaming_active.lock();
        let status = self.check_gaming_now(was_gaming);
        *self.on_ac_power.lock() = status.on_ac_power;

        let busy_or_recent = self.active_inference_count.load(Ordering::SeqCst) > 0
            || self
                .gaming_last_used_at
                .lock()
                .map(|t| t.elapsed() < Duration::from_secs(25))
                .unwrap_or(false);

        let was_active = *self.gaming_active.lock();
        if status.active {
            *self.gaming_active.lock() = true;
            *self.gaming_reason.lock() = status.reason.clone();
            *self.gaming_ended_at.lock() = None;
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
                self.unload_gpu_slots();
            }
        } else if was_active {
            let mut ended = self.gaming_ended_at.lock();
            let start = *ended.get_or_insert_with(Instant::now);
            if start.elapsed() >= Duration::from_secs(cooldown)
                && (status.free_vram_mib >= min_free || self.hardware.gpus.is_empty())
            {
                *self.gaming_active.lock() = false;
                *self.gaming_reason.lock() = None;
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
            && let Ok(_cpu_gate) = self.cpu_gate.try_lock()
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
                (*self.attached_external_gpu.lock()
                    || is_local_port_alive(self.primary_port))
                .then(|| format!("{} (external/serve)", self.primary_model_id()))
            });
        let active_secondary_gpu_model = Self::reap_dead_slot(&self.secondary_gpu_proc, "GPU2");
        let active_ram_model = Self::reap_dead_slot(&self.cpu_proc, "RAM");
        let any_active = active_gpu_model.is_some()
            || active_secondary_gpu_model.is_some()
            || active_ram_model.is_some();
        let idle_for_secs = if any_active
            && self.active_inference_count.load(Ordering::SeqCst) == 0
        {
            let guard = self.gaming_last_used_at.lock();
            guard.map(|t| t.elapsed().as_secs())
        } else {
            None
        };
        EngineRuntimeStatus {
            active_gpu_model,
            active_secondary_gpu_model,
            active_ram_model,
            always_load_when_idle: self.always_load_when_idle,
            idle_unload_secs: self.idle_unload_secs,
            idle_for_secs,
            gaming_mode: *self.gaming_active.lock(),
            gaming_reason: self.gaming_reason.lock().clone(),
            on_ac_power: *self.on_ac_power.lock(),
            warnings: self.warnings.lock().clone(),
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

    fn tap_sse_stream_for_debug(
        &self,
        model_id: &str,
        started: Instant,
        resp: OpenAiChatResponse,
    ) -> OpenAiChatResponse {
        if self.debug_tx.receiver_count() == 0 {
            return resp;
        }
        let debug_tx = self.debug_tx.clone();
        let model = model_id.to_string();
        let (tx, rx) = tokio::sync::mpsc::channel::<std::io::Result<axum::body::Bytes>>(64);
        match resp {
            OpenAiChatResponse::Stream {
                mut response,
                lease,
            } => {
                tokio::spawn(async move {
                    let mut sse_buf = String::new();
                    let mut splitter = SseThinkTagSplitter::default();
                    let mut comp_tokens: Option<u64> = None;
                    loop {
                        match response.chunk().await {
                            Ok(Some(chunk)) => {
                                parse_sse_bytes_for_debug(
                                    &debug_tx,
                                    &model,
                                    &mut sse_buf,
                                    &mut splitter,
                                    &mut comp_tokens,
                                    &chunk,
                                );
                                if tx.send(Ok(chunk)).await.is_err() {
                                    break;
                                }
                            }
                            Ok(None) => break,
                            Err(err) => {
                                let _ = debug_tx.send(LiveDebugEvent {
                                    ts: chrono::Local::now().format("%H:%M:%S%.3f").to_string(),
                                    kind: "ERR".to_string(),
                                    model: Some(model.clone()),
                                    detail: format!("stream error: {err}"),
                                });
                                let _ = tx.send(Err(std::io::Error::other(err))).await;
                                break;
                            }
                        }
                    }
                    flush_sse_debug_done(&debug_tx, &model, started, comp_tokens);
                });
                OpenAiChatResponse::SseChannel { rx, lease }
            }
            OpenAiChatResponse::SseChannel {
                rx: mut inner_rx,
                lease,
            } => {
                tokio::spawn(async move {
                    let mut sse_buf = String::new();
                    let mut splitter = SseThinkTagSplitter::default();
                    let mut comp_tokens: Option<u64> = None;
                    while let Some(item) = inner_rx.recv().await {
                        match item {
                            Ok(chunk) => {
                                parse_sse_bytes_for_debug(
                                    &debug_tx,
                                    &model,
                                    &mut sse_buf,
                                    &mut splitter,
                                    &mut comp_tokens,
                                    &chunk,
                                );
                                if tx.send(Ok(chunk)).await.is_err() {
                                    break;
                                }
                            }
                            Err(err) => {
                                let _ = tx.send(Err(err)).await;
                                break;
                            }
                        }
                    }
                    flush_sse_debug_done(&debug_tx, &model, started, comp_tokens);
                });
                OpenAiChatResponse::SseChannel { rx, lease }
            }
            other => other,
        }
    }

    fn set_live_op(&self, op: Option<String>) {
        *self.live_active_op.lock() = op;
    }

    pub fn live_debug_tick_snapshot(&self) -> Value {
        let active_model = self
            .gpu_proc
            .lock()
            .as_ref()
            .map(|p| p.model_id.clone())
            .or_else(|| self.secondary_gpu_proc.lock().as_ref().map(|p| p.model_id.clone()))
            .or_else(|| self.cpu_proc.lock().as_ref().map(|p| p.model_id.clone()));
        let active_op = self.live_active_op.lock().clone();
        json!({
            "ts": chrono::Local::now().format("%H:%M:%S").to_string(),
            "active_model": active_model,
            "active_op": active_op,
        })
    }

    pub fn live_ps_snapshot(&self) -> LivePsSnapshot {
        let status = self.status();
        let (gpus, pid_vram) = std::thread::scope(|s| {
            let t_gpu = s.spawn(query_live_gpu_telemetry);
            let t_pid = s.spawn(query_gpu_compute_vram_by_pid);
            (
                t_gpu.join().unwrap_or_default(),
                t_pid.join().unwrap_or_default(),
            )
        });

        let mut sys = self.live_sys.lock();
        sys.refresh_memory();
        sys.refresh_cpu_usage();
        sys.refresh_processes_specifics(
            ProcessesToUpdate::All,
            true,
            sysinfo::ProcessRefreshKind::new().with_memory().with_cpu(),
        );

        let managed_gpu = self
            .gpu_proc
            .lock()
            .as_ref()
            .map(|p| (p.child.id(), p.model_id.clone(), p.port, "model-server"));
        let managed_gpu2 = self
            .secondary_gpu_proc
            .lock()
            .as_ref()
            .map(|p| (p.child.id(), p.model_id.clone(), p.port, "gpu-partition-2"));
        let managed_cpu = self
            .cpu_proc
            .lock()
            .as_ref()
            .map(|p| (p.child.id(), p.model_id.clone(), p.port, "ram-fast-slot"));
        let managed_slots: Vec<(u32, String, u16, &str)> = [managed_gpu, managed_gpu2, managed_cpu]
            .into_iter()
            .flatten()
            .collect();

        let self_pid = std::process::id();
        let cpu_count = sys.cpus().len();
        let mut processes = Vec::new();
        for (pid, proc_info) in sys.processes() {
            if proc_info.thread_kind().is_some() {
                continue;
            }
            let raw_pid = pid.as_u32();
            let pname = proc_info.name().to_string_lossy().to_string();
            let matched_slot = managed_slots.iter().find(|(mpid, _, _, _)| *mpid == raw_pid);
            let is_engine_proc = raw_pid == self_pid
                || matched_slot.is_some()
                || pname.contains("llama-server")
                || pname.contains("sd-cli");
            if !is_engine_proc {
                continue;
            }
            let (role, model_id, port) = if raw_pid == self_pid {
                ("daemon".to_string(), None, None)
            } else if let Some((_, mid, mport, slot_role)) = matched_slot {
                ((*slot_role).to_string(), Some(mid.clone()), Some(*mport))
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
            active_op: self.live_active_op.lock().clone(),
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
            let slot_opt = if port == self.primary_port {
                Some(&self.gpu_proc)
            } else if port == self.secondary_gpu_port {
                Some(&self.secondary_gpu_proc)
            } else if port == self.cpu_port {
                Some(&self.cpu_proc)
            } else {
                None
            };
            if let Some(slot) = slot_opt {
                let mut guard = slot.lock();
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
        if self.debug_tx.receiver_count() > 0 {
            self.emit_live_event(
                "INPUT",
                Some(&chosen),
                format_debug_input_markdown("api/chat", false, &messages, None),
            );
        }

        let chosen_model = self
            .find_available_runtime_model(&chosen)
            .with_context(|| self.explain_unavailable_model(&chosen))?;
        if chosen_model.is_external() {
            let spec = self.resolve_external_spec(&chosen_model)?;
            let lease = OwnedChatLease {
                _gate: None,
                _inference: None,
                _ephemeral: None,
            };
            let ext_payload = json!({
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            });
            return match ExternalProviderClient::chat_completion(
                &self.http,
                &spec,
                ext_payload,
                false,
                lease,
            )
            .await?
            {
                OpenAiChatResponse::Json(body) => {
                    if self.debug_tx.receiver_count() > 0 {
                        let (think, out) = extract_debug_think_and_out(&body);
                        if !think.is_empty() {
                            self.emit_live_event("THINK", Some(&chosen), think);
                        }
                        if !out.is_empty() {
                            self.emit_live_event("OUT", Some(&chosen), out);
                        }
                    }
                    let comp = body
                        .pointer("/usage/completion_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    self.emit_live_event(
                        "DONE",
                        Some(&chosen),
                        format!("external/{} {}ms tokens={comp}", spec.provider_name, started.elapsed().as_millis()),
                    );
                    self.set_live_op(None);
                    Ok(body)
                }
                OpenAiChatResponse::UpstreamError { status, body } => {
                    bail!("External provider error ({status}): {body}");
                }
                OpenAiChatResponse::Stream { .. } | OpenAiChatResponse::SseChannel { .. } => {
                    bail!("Unexpected stream response from non-streaming external call");
                }
            };
        }
        let gaming_now = *self.gaming_active.lock();
        let placement = self.plan_model_placement_with_vram(
            &chosen_model,
            current_free_vram_mib(),
            gaming_now,
        );
        let (target_port, _ephemeral) = self
            .ensure_model_ready_for_placement(&chosen, &placement)
            .await?;

        match self
            .post_chat_completions(
                target_port,
                &chosen,
                messages.clone(),
                temperature,
                max_tokens,
            )
            .await
        {
            Ok(v) => {
                if self.debug_tx.receiver_count() > 0 {
                    let (think, out) = extract_debug_think_and_out(&v);
                    if !think.is_empty() {
                        self.emit_live_event("THINK", Some(&chosen), think);
                    }
                    if !out.is_empty() {
                        self.emit_live_event("OUT", Some(&chosen), out);
                    }
                }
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
                if self.ensure_cpu_model(&chosen).is_ok()
                    && self.wait_server_ready(self.cpu_port, 90).await.is_ok()
                    && let Ok(v) = self
                        .post_chat_completions(
                            self.cpu_port,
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
            .find_available_runtime_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?;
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

    async fn post_chat_completions(
        &self,
        port: u16,
        model_id: &str,
        messages: Vec<Value>,
        temperature: f32,
        max_tokens: u32,
    ) -> Result<Value> {
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let model = self.find_runtime_model(model_id);
        let is_ocr = model
            .as_ref()
            .is_some_and(|m| m.backend.as_deref() == Some("llama_ocr2"));
        let is_thinking = model
            .as_ref()
            .is_some_and(ManifestModel::is_thinking_model);
        let (top_p, min_p, repeat_penalty, presence_penalty, frequency_penalty) = if is_ocr {
            (1.0, 0.0, 1.0, 0.0, 0.0)
        } else if is_thinking {
            // Preserve natural chain-of-thought sampling for thinking/reasoning models.
            (0.95, 0.0, 1.05, 0.0, 0.0)
        } else {
            (0.90, 0.05, 1.08, 0.1, 0.05)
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
            && self.gpu_proc.lock().is_none()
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

    /// Serves an OpenAI `/v1/chat/completions` request (streaming or JSON), with hard-bound
    /// in-process internal brain delegation so any model can invoke any other available model
    /// directly via `ModelSupervisor` without external HTTP/API orchestration.
    pub async fn openai_chat_completions(
        self: &Arc<Self>,
        model_id: &str,
        mut payload: Value,
    ) -> Result<OpenAiChatResponse> {
        let brain_cfg = self.brain_config();
        if !brain_cfg.enabled {
            bail!("Brain core is disabled in config.json (brain.enabled = false)");
        }
        let explicit_internal_brain = payload
            .as_object_mut()
            .and_then(|obj| obj.remove("internal_brain"))
            .and_then(|v| v.as_bool());
        let explicit_soul = payload
            .as_object_mut()
            .and_then(|obj| obj.remove("soul"))
            .and_then(|v| v.as_bool());
        let request_source = payload
            .as_object_mut()
            .and_then(|obj| obj.remove("_aieco_source"))
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_else(|| "runtime/chat".to_string());
        let allowed_models: Option<Vec<String>> = payload
            .as_object_mut()
            .and_then(|obj| obj.remove("allowed_models"))
            .and_then(|v| v.as_array().cloned())
            .map(|arr| {
                arr.into_iter()
                    .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                    .filter(|s| !s.is_empty())
                    .collect()
            });
        const RUNAWAY_HOP_LIMIT: usize = 12;
        let explicit_max_hops = payload
            .as_object_mut()
            .and_then(|obj| obj.remove("max_hops"))
            .and_then(|v| v.as_u64())
            .map(|h| (h as usize).max(1));
        let max_hops: usize = explicit_max_hops.unwrap_or(RUNAWAY_HOP_LIMIT);
        let has_other_models = self.available_runtime_models().into_iter().any(|m| {
            m.id != model_id
                && allowed_models
                    .as_ref()
                    .is_none_or(|list| list.iter().any(|a| a == &m.id))
        });
        let is_ocr_backend = self
            .find_available_runtime_model(model_id)
            .is_some_and(|m| m.backend.as_deref() == Some("llama_ocr2"));
        let internal_brain_enabled = !is_ocr_backend
            && brain_cfg.internal_brain
            && match explicit_internal_brain {
                Some(flag) => flag && has_other_models,
                None => has_other_models,
            };

        // Keep Soul and Self-State active across Brain-coupled chat models unless disabled
        // (disabled for llama_ocr2 whose template rejects system-role prompts).
        let soul_active = !is_ocr_backend && self.soul_enabled() && explicit_soul.unwrap_or(true);

        let logger = self.active_logger();
        let mut flow = if logger.is_some() {
            let msg_count = payload
                .get("messages")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let is_stream_req = payload
                .get("stream")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let f = FlowTrace::start(
                logger,
                &request_source,
                model_id,
                &format!(
                    "msgs={msg_count}, stream={is_stream_req}, brain={internal_brain_enabled}, soul={soul_active}"
                ),
            );
            if f.is_level_enabled(LogLevel::Trace)
                && let Some(preview) = payload
                    .get("messages")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.last())
                    .and_then(|m| m.get("content"))
                    .and_then(Value::as_str)
            {
                f.stage(
                    LogLevel::Trace,
                    "prompt",
                    format!(
                        "user -> {model_id}: \"{}\"",
                        sanitize_single_line(preview, 140)
                    ),
                );
            }
            f
        } else {
            FlowTrace::disabled()
        };

        if soul_active {
            if let Some(Value::Array(msgs)) =
                payload.as_object_mut().and_then(|obj| obj.remove("messages"))
            {
                let soul_block = self.build_soul_prompt_block(model_id);
                payload["messages"] = Value::Array(inject_soul_system_prompt(msgs, &soul_block));
            }
        } else if let Some(obj) = payload.as_object_mut() {
            obj.insert("_aieco_suppress_soul".to_string(), json!(true));
        }

        if !internal_brain_enabled {
            let res = self
                .run_single_chat_completion_with_flow(model_id, &mut payload, Some(&flow))
                .await;
            match &res {
                Ok(OpenAiChatResponse::Json(body)) => {
                    let comp = body
                        .pointer("/usage/completion_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    flow.finish(&format!("direct, tokens={comp}"));
                }
                Ok(OpenAiChatResponse::Stream { .. } | OpenAiChatResponse::SseChannel { .. }) => {
                    flow.finish("direct, streaming");
                }
                Ok(OpenAiChatResponse::UpstreamError { status, .. }) => {
                    flow.fail(&format!("HTTP {status}"));
                }
                Err(err) => flow.fail(&err.to_string()),
            }
            return res;
        }

        let original_stream = payload
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let suppress_thinking = payload
            .get("_aieco_suppress_thinking")
            .and_then(Value::as_bool)
            .unwrap_or(self.disable_thinking);

        let Some(Value::Array(base_messages)) =
            payload.as_object_mut().and_then(|obj| obj.remove("messages"))
        else {
            let res = self
                .run_single_chat_completion_with_flow(model_id, &mut payload, Some(&flow))
                .await;
            match &res {
                Ok(OpenAiChatResponse::Json(_)) => flow.finish("direct"),
                Ok(OpenAiChatResponse::Stream { .. } | OpenAiChatResponse::SseChannel { .. }) => {
                    flow.finish("direct, streaming");
                }
                Ok(OpenAiChatResponse::UpstreamError { status, .. }) => {
                    flow.fail(&format!("HTTP {status}"));
                }
                Err(err) => flow.fail(&err.to_string()),
            }
            return res;
        };

        let brain_prompt =
            self.build_internal_brain_prompt_scoped(model_id, allowed_models.as_deref());
        let mut working_messages = inject_internal_brain_system_prompt(base_messages, &brain_prompt);
        let mut delegation_chain: Vec<String> = Vec::new();
        let mut exchange = DelegationExchangeState::default();
        let mut accumulated_soul_memories: Vec<Value> = Vec::new();
        let caller_supports_vision = self
            .find_available_runtime_model(model_id)
            .is_some_and(|m| m.supports("vision"));

        let mut hop: usize = 0;
        let mut inspects_used: usize = 0;
        const MAX_FREE_INSPECTS: usize = 4;
        let mut seen_delegations: std::collections::HashSet<(String, String)> =
            std::collections::HashSet::new();

        while hop <= max_hops {
            // Keep decision hops non-streaming so we can intercept <aieco_delegate>;
            // if we already delegated and reached the final hop, allow native streaming.
            let use_native_stream = original_stream
                && !delegation_chain.is_empty()
                && hop == max_hops;
            payload["stream"] = json!(use_native_stream);
            if !soul_active {
                payload["_aieco_suppress_soul"] = json!(true);
            }
            payload["messages"] = Value::Array(std::mem::take(&mut working_messages));

            let resp = match self
                .run_single_chat_completion_with_flow(model_id, &mut payload, Some(&flow))
                .await
            {
                Ok(r) => r,
                Err(err) => {
                    flow.fail(&err.to_string());
                    return Err(err);
                }
            };
            // Move working_messages back out of shared payload without cloning.
            if let Some(Value::Array(msgs)) =
                payload.as_object_mut().and_then(|obj| obj.remove("messages"))
            {
                working_messages = msgs;
            }
            match resp {
                OpenAiChatResponse::Json(mut body) => {
                    if let Some(Value::Array(hop_memories)) = body
                        .as_object_mut()
                        .and_then(|obj| obj.remove("aieco_soul_memories_added"))
                    {
                        accumulated_soul_memories.extend(hop_memories);
                    }
                    let content = body
                        .pointer("/choices/0/message/content")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if let Some(reasoning) = body
                        .pointer("/choices/0/message/reasoning_content")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        self.emit_live_event(
                            "THINK",
                            Some(model_id),
                            sanitize_single_line(reasoning, 180),
                        );
                    }
                    if let Some(queries) = parse_recall_requests(&content)
                        && inspects_used < MAX_FREE_INSPECTS
                    {
                        let recalled = self.recall_knowledge(
                            model_id,
                            &queries,
                            allowed_models.as_deref(),
                        );
                        inspects_used += 1;
                        flow.stage(
                            LogLevel::Info,
                            "recall",
                            format!(
                                "{model_id} recalled [{}] ({} chars, free={inspects_used}/{MAX_FREE_INSPECTS})",
                                queries.join(", "),
                                recalled.len()
                            ),
                        );
                        self.emit_live_event(
                            "RECALL",
                            Some(model_id),
                            format!("Recalled [{}]", queries.join(", ")),
                        );
                        working_messages.push(json!({"role": "assistant", "content": content}));
                        working_messages.push(json!({"role": "user", "content": recalled}));
                        continue;
                    }
                    if let Some(reqs) = parse_internal_delegations(&content) {
                        let all_inspect = reqs.iter().all(|r| r.inspect_targets().is_some());
                        if all_inspect && inspects_used < MAX_FREE_INSPECTS {
                            let mut targets = Vec::new();
                            for r in &reqs {
                                if let Some(list) = r.inspect_targets() {
                                    targets.extend(list);
                                }
                            }
                            let details = self.inspect_peers_details(
                                model_id,
                                &targets,
                                allowed_models.as_deref(),
                            );
                            inspects_used += 1;
                            flow.stage(
                                LogLevel::Info,
                                "inspect",
                                format!(
                                    "{model_id} asked peer details [{}] ({} chars, free_inspect={inspects_used}/{MAX_FREE_INSPECTS})",
                                    targets.join(", "),
                                    details.len()
                                ),
                            );
                            self.emit_live_event(
                                "INSPECT",
                                Some(model_id),
                                format!("Inspected peers [{}]", targets.join(", ")),
                            );
                            working_messages.push(json!({"role": "assistant", "content": content}));
                            working_messages.push(json!({"role": "user", "content": details}));
                            continue;
                        }
                        if hop < max_hops {
                            let has_prev_dep = reqs.iter().any(|r| {
                                r.prompt.as_deref().is_some_and(|p| p.contains("$prev"))
                                    || r.image_base64
                                        .as_deref()
                                        .is_some_and(|b| b.contains("$prev"))
                            });
                            let can_parallel = reqs.len() > 1 && !has_prev_dep;
                            let mut combined_results = Vec::new();
                            let mut ran_peer = false;
                            let mut pending_parallel: Vec<(
                                usize,
                                String,
                                InternalDelegationRequest,
                            )> = Vec::new();
                            let mut ordered_slots: Vec<Option<String>> = vec![None; reqs.len()];

                            for (idx, req) in reqs.into_iter().enumerate() {
                                if let Some(targets) = req.inspect_targets() {
                                    let details = self.inspect_peers_details(
                                        model_id,
                                        &targets,
                                        allowed_models.as_deref(),
                                    );
                                    ordered_slots[idx] = Some(details);
                                    continue;
                                }
                                let target_ref = req.model.trim();
                                let resolved_id = self
                                    .resolve_brain_target_id(target_ref)
                                    .unwrap_or_else(|| target_ref.to_string());
                                if resolved_id == model_id {
                                    flow.stage(
                                        LogLevel::Warn,
                                        "route",
                                        format!("skipped self-delegation {model_id} -> {model_id}"),
                                    );
                                    ordered_slots[idx] = Some(format!(
                                        "[AIECO_DELEGATION_ERROR model=\"{resolved_id}\"]Self-delegation is not allowed; answer directly.[/AIECO_DELEGATION_ERROR]"
                                    ));
                                    continue;
                                }
                                let dedup_key = (
                                    resolved_id.clone(),
                                    req.prompt
                                        .as_deref()
                                        .unwrap_or("")
                                        .trim()
                                        .to_ascii_lowercase(),
                                );
                                if !seen_delegations.insert(dedup_key) {
                                    flow.stage(
                                        LogLevel::Warn,
                                        "route",
                                        format!("stopped duplicate delegation loop -> {resolved_id}"),
                                    );
                                    ordered_slots[idx] = Some(format!(
                                        "[AIECO_DELEGATION_NOTICE]'{resolved_id}' already ran for this prompt. Do NOT emit <aieco_delegate> again; answer the user directly now.[/AIECO_DELEGATION_NOTICE]"
                                    ));
                                    continue;
                                }
                                if let Some(ref allowed) = allowed_models
                                    && !allowed.iter().any(|a| a == &resolved_id)
                                {
                                    flow.stage(
                                        LogLevel::Warn,
                                        "route",
                                        format!("blocked out-of-scope delegation {model_id} -> {resolved_id}"),
                                    );
                                    ordered_slots[idx] = Some(format!(
                                        "[AIECO_DELEGATION_ERROR model=\"{resolved_id}\"]Model '{resolved_id}' is outside the caller's allowed_models scope.[/AIECO_DELEGATION_ERROR]"
                                    ));
                                    continue;
                                }

                                if flow.is_active() {
                                    let pass_summary = format_delegation_pass_summary(&req, &exchange);
                                    flow.pass(
                                        model_id,
                                        &resolved_id,
                                        format!("hop={}, {pass_summary}", hop + 1),
                                    );
                                }
                                self.emit_live_event(
                                    "DELEGATE",
                                    Some(&resolved_id),
                                    format!(
                                        "{model_id} -> {resolved_id} ({})",
                                        if can_parallel { "parallel" } else { "in-process" }
                                    ),
                                );
                                ran_peer = true;
                                if can_parallel {
                                    pending_parallel.push((idx, resolved_id, req));
                                    continue;
                                }
                                let remaining_hops = max_hops.saturating_sub(hop + 1);
                                match self
                                    .execute_internal_delegation(
                                        &resolved_id,
                                        model_id,
                                        &req,
                                        &working_messages,
                                        suppress_thinking,
                                        soul_active,
                                        allowed_models.as_deref(),
                                        remaining_hops,
                                        &mut flow,
                                        &mut exchange,
                                    )
                                    .await
                                {
                                    Ok(output) => {
                                        delegation_chain.push(resolved_id.clone());
                                        ordered_slots[idx] = Some(format!(
                                            "[AIECO_DELEGATION_RESULT model=\"{resolved_id}\"]\n{output}\n[/AIECO_DELEGATION_RESULT]"
                                        ));
                                    }
                                    Err(err) => {
                                        flow.stage(
                                            LogLevel::Warn,
                                            "route",
                                            format!("{resolved_id} -> {model_id} error: {err}"),
                                        );
                                        tracing::warn!(
                                            "Internal brain delegation '{model_id}' -> '{resolved_id}' failed: {err}"
                                        );
                                        ordered_slots[idx] = Some(format!(
                                            "[AIECO_DELEGATION_ERROR model=\"{resolved_id}\"]{err}[/AIECO_DELEGATION_ERROR]"
                                        ));
                                    }
                                }
                            }

                            if !pending_parallel.is_empty() {
                                let remaining_hops = max_hops.saturating_sub(hop + 1);
                                let mut it = pending_parallel.into_iter();
                                while let Some(first) = it.next() {
                                    let second = it.next();
                                    let third = it.next();
                                    let fourth = it.next();

                                    let run_one = |item: Option<(usize, String, InternalDelegationRequest)>| {
                                        let msgs_ref = &working_messages;
                                        let allowed_ref = allowed_models.as_deref();
                                        let mut sub_ex = exchange.clone();
                                        sub_ex.hop_images_for_caller.clear();
                                        sub_ex.artifacts.clear();
                                        async move {
                                            let (idx, resolved_id, req) = item?;
                                            let mut sub_flow = FlowTrace::disabled();
                                            let res = self
                                                .execute_internal_delegation(
                                                    &resolved_id,
                                                    model_id,
                                                    &req,
                                                    msgs_ref,
                                                    suppress_thinking,
                                                    soul_active,
                                                    allowed_ref,
                                                    remaining_hops,
                                                    &mut sub_flow,
                                                    &mut sub_ex,
                                                )
                                                .await;
                                            Some((idx, resolved_id, res, sub_ex))
                                        }
                                    };

                                    let (r1, r2, r3, r4) = tokio::join!(
                                        run_one(Some(first)),
                                        run_one(second),
                                        run_one(third),
                                        run_one(fourth),
                                    );
                                    for (idx, resolved_id, res, sub_ex) in
                                        [r1, r2, r3, r4].into_iter().flatten()
                                    {
                                        match res {
                                            Ok(output) => {
                                                delegation_chain.push(resolved_id.clone());
                                                ordered_slots[idx] = Some(format!(
                                                    "[AIECO_DELEGATION_RESULT model=\"{resolved_id}\"]\n{output}\n[/AIECO_DELEGATION_RESULT]"
                                                ));
                                                exchange
                                                    .hop_images_for_caller
                                                    .extend(sub_ex.hop_images_for_caller);
                                                exchange.artifacts.extend(sub_ex.artifacts);
                                                if sub_ex.last_text.is_some() {
                                                    exchange.last_text = sub_ex.last_text;
                                                    exchange.last_text_model =
                                                        sub_ex.last_text_model;
                                                }
                                                if sub_ex.last_image_base64.is_some() {
                                                    exchange.last_image_model =
                                                        sub_ex.last_image_model;
                                                    exchange.last_image_path =
                                                        sub_ex.last_image_path;
                                                    exchange.last_image_mime =
                                                        sub_ex.last_image_mime;
                                                    exchange.last_image_base64 =
                                                        sub_ex.last_image_base64;
                                                }
                                            }
                                            Err(err) => {
                                                flow.stage(
                                                    LogLevel::Warn,
                                                    "route",
                                                    format!(
                                                        "{resolved_id} -> {model_id} error: {err}"
                                                    ),
                                                );
                                                ordered_slots[idx] = Some(format!(
                                                    "[AIECO_DELEGATION_ERROR model=\"{resolved_id}\"]{err}[/AIECO_DELEGATION_ERROR]"
                                                ));
                                            }
                                        }
                                    }
                                }
                            }

                            for slot in ordered_slots.into_iter().flatten() {
                                combined_results.push(slot);
                            }
                            if ran_peer {
                                hop += 1;
                            } else {
                                hop = max_hops;
                            }

                            working_messages.push(json!({"role": "assistant", "content": content}));
                            let synthesis_text = format!(
                                "{}\nPeer execution succeeded. Answer the user directly now using these results (do NOT repeat the same <aieco_delegate> call; only emit another <aieco_delegate> if a distinct remaining item was requested).",
                                combined_results.join("\n\n")
                            );
                            let hop_images = std::mem::take(&mut exchange.hop_images_for_caller);
                            if caller_supports_vision && !hop_images.is_empty() {
                                let mut parts = vec![json!({"type": "text", "text": synthesis_text})];
                                for (mime, b64) in hop_images {
                                    parts.push(json!({
                                        "type": "image_url",
                                        "image_url": {"url": format!("data:{mime};base64,{b64}")}
                                    }));
                                }
                                working_messages.push(json!({"role": "user", "content": parts}));
                            } else {
                                working_messages.push(json!({"role": "user", "content": synthesis_text}));
                            }
                            continue;
                        }
                    }

                    if !delegation_chain.is_empty() {
                        body["aieco_delegation_chain"] = json!(delegation_chain);
                    }
                    if let Some(raw_msg) = body
                        .pointer("/choices/0/message/content")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                    {
                        let cleaned_recall = strip_recall_tags(&raw_msg);
                        let msg = if !delegation_chain.is_empty() {
                            strip_delegation_tags(&cleaned_recall)
                        } else {
                            cleaned_recall
                        };
                        let final_msg = if !delegation_chain.is_empty()
                            && hop >= max_hops
                            && explicit_max_hops.is_none()
                        {
                            if msg.is_empty() {
                                format!("[Stopped: delegation chain exceeded {max_hops} steps.]")
                            } else {
                                format!("{msg}\n\n[Stopped: delegation chain exceeded {max_hops} steps.]")
                            }
                        } else {
                            msg
                        };
                        body["choices"][0]["message"]["content"] = json!(final_msg);
                    }
                    if !exchange.artifacts.is_empty() {
                        body["aieco_artifacts"] = json!(exchange.artifacts);
                    }
                    if !accumulated_soul_memories.is_empty() {
                        body["aieco_soul_memories_added"] = Value::Array(accumulated_soul_memories);
                    }
                    let comp = body
                        .pointer("/usage/completion_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    flow.finish(&format!(
                        "hops={}, tokens={comp}",
                        delegation_chain.len()
                    ));
                    return Ok(OpenAiChatResponse::Json(body));
                }
                other => {
                    match &other {
                        OpenAiChatResponse::Stream { .. } | OpenAiChatResponse::SseChannel { .. } => {
                            flow.finish(&format!("hops={}, streaming", delegation_chain.len()));
                        }
                        OpenAiChatResponse::UpstreamError { status, .. } => {
                            flow.fail(&format!("HTTP {status}"));
                        }
                        OpenAiChatResponse::Json(_) => {}
                    }
                    return Ok(other);
                }
            }
        }

        unreachable!("internal brain loop always returns on final hop")
    }

    /// Executes a single OpenAI `/v1/chat/completions` hop against `llama-server` while holding
    /// the serialized operation gate, active inference guard, and any ephemeral child handle.
    async fn ensure_model_ready_for_placement(
        &self,
        model_id: &str,
        placement: &PlacementTarget,
    ) -> Result<(u16, Option<EphemeralServerHandle>)> {
        match placement {
            PlacementTarget::FastRamSlot => {
                self.ensure_cpu_model(model_id)?;
                self.wait_server_ready(self.cpu_port, 90).await?;
                Ok((self.cpu_port, None))
            }
            PlacementTarget::SecondaryGpu { partition_budget_mib } => {
                if let Err(err) = self.ensure_secondary_gpu_model(model_id, *partition_budget_mib)
                    .and_then(|_| Ok(()))
                {
                    tracing::warn!(
                        "2nd GPU partition load for '{model_id}' failed ({err}); falling back to Fast RAM slot"
                    );
                    self.ensure_cpu_model(model_id)?;
                    self.wait_server_ready(self.cpu_port, 90).await?;
                    return Ok((self.cpu_port, None));
                }
                if let Err(wait_err) = self.wait_server_ready(self.secondary_gpu_port, 60).await {
                    tracing::warn!(
                        "2nd GPU partition '{model_id}' startup failed ({wait_err}); falling back to Fast RAM slot"
                    );
                    self.unload_secondary_gpu_model();
                    self.ensure_cpu_model(model_id)?;
                    self.wait_server_ready(self.cpu_port, 90).await?;
                    return Ok((self.cpu_port, None));
                }
                Ok((self.secondary_gpu_port, None))
            }
            PlacementTarget::PrimaryGpu => self.ensure_model_ready_on_port(model_id).await,
            PlacementTarget::ExternalRemote { .. } => {
                bail!("ExternalRemote models do not bind a local server port")
            }
        }
    }

    async fn retry_chat_with_cpu_offload(
        &self,
        model_id: &str,
        placement: &PlacementTarget,
        payload: &Value,
    ) -> Result<reqwest::Response> {
        let retry_port = match placement {
            PlacementTarget::FastRamSlot => {
                self.unload_cpu_model();
                self.ensure_cpu_model(model_id)?;
                self.wait_server_ready(self.cpu_port, 90).await?;
                self.cpu_port
            }
            PlacementTarget::SecondaryGpu { .. } => {
                self.unload_secondary_gpu_model();
                self.ensure_cpu_model(model_id)?;
                self.wait_server_ready(self.cpu_port, 90).await?;
                self.cpu_port
            }
            PlacementTarget::PrimaryGpu => {
                self.ensure_gpu_model_with_offload(model_id, true)?;
                self.wait_server_ready(self.primary_port, 90).await?;
                self.primary_port
            }
            PlacementTarget::ExternalRemote { .. } => {
                bail!("ExternalRemote models do not use CPU offload retry")
            }
        };
        let retry_url = format!("http://127.0.0.1:{retry_port}/v1/chat/completions");
        Ok(self.http.post(&retry_url).json(payload).send().await?)
    }

    /// Normalize OpenAI chat payloads for `llama_ocr2` (`Unlimited-OCR-2`):
    /// strip `system` role messages and place `image_url` parts before `text`
    /// parts so the model's Jinja template produces valid text+media tokens.
    fn normalize_llama_ocr2_payload(payload: &mut Value) {
        let Some(messages) = payload.get_mut("messages").and_then(Value::as_array_mut) else {
            return;
        };
        let mut system_notes = Vec::new();
        let mut filtered = Vec::with_capacity(messages.len());
        for msg in std::mem::take(messages) {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
            if role == "system" {
                if let Some(txt) = msg.get("content").and_then(Value::as_str) {
                    let trimmed = txt.trim();
                    if !trimmed.is_empty() && !trimmed.starts_with("[AIECO_") {
                        system_notes.push(trimmed.to_string());
                    }
                }
                continue;
            }
            filtered.push(msg);
        }
        let sys_prefix = system_notes.join("\n");
        let mut applied_sys = sys_prefix.is_empty();
        for msg in &mut filtered {
            if msg.get("role").and_then(Value::as_str) != Some("user") {
                continue;
            }
            match msg.get_mut("content") {
                Some(Value::Array(parts)) => {
                    let mut image_parts = Vec::new();
                    let mut text_parts = Vec::new();
                    let mut other_parts = Vec::new();
                    for part in std::mem::take(parts) {
                        match part.get("type").and_then(Value::as_str) {
                            Some("image_url") => image_parts.push(part),
                            Some("text") => {
                                if let Some(t) = part.get("text").and_then(Value::as_str) {
                                    let trimmed = t.trim();
                                    if !trimmed.is_empty() {
                                        text_parts.push(trimmed.to_string());
                                    }
                                }
                            }
                            _ => other_parts.push(part),
                        }
                    }
                    let mut combined = if !applied_sys {
                        applied_sys = true;
                        if text_parts.is_empty() {
                            sys_prefix.clone()
                        } else {
                            format!("{sys_prefix}\n{}", text_parts.join("\n"))
                        }
                    } else {
                        text_parts.join("\n")
                    };
                    if combined.trim().is_empty() || !combined.trim_start().starts_with("OCR:") {
                        combined = "OCR:".to_string();
                    }
                    parts.extend(image_parts);
                    parts.push(json!({"type": "text", "text": combined}));
                    parts.extend(other_parts);
                }
                Some(Value::String(s)) => {
                    if !applied_sys {
                        applied_sys = true;
                        if s.trim().is_empty() {
                            *s = sys_prefix.clone();
                        } else {
                            *s = format!("{sys_prefix}\n{s}");
                        }
                    }
                    if s.trim().is_empty() {
                        *s = "Extract all text from this image.".to_string();
                    }
                }
                _ => {}
            }
        }
        *messages = filtered;
    }

    async fn run_single_chat_completion_with_flow(
        self: &Arc<Self>,
        model_id: &str,
        payload: &mut Value,
        flow: Option<&FlowTrace>,
    ) -> Result<OpenAiChatResponse> {
        let suppress_thinking = payload
            .as_object_mut()
            .and_then(|obj| obj.remove("_aieco_suppress_thinking"))
            .and_then(|v| v.as_bool())
            .unwrap_or(self.disable_thinking);
        let suppress_soul = payload
            .as_object_mut()
            .and_then(|obj| obj.remove("_aieco_suppress_soul"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let soul_capture_active = self.soul_enabled() && !suppress_soul;
        let is_ocr_backend = self
            .find_available_runtime_model(model_id)
            .is_some_and(|m| m.backend.as_deref() == Some("llama_ocr2"));
        if is_ocr_backend {
            Self::normalize_llama_ocr2_payload(payload);
            if let Some(obj) = payload.as_object_mut() {
                obj.entry("top_p".to_string()).or_insert_with(|| json!(1.0));
                obj.entry("min_p".to_string()).or_insert_with(|| json!(0.0));
                obj.entry("repeat_penalty".to_string()).or_insert_with(|| json!(1.0));
            }
        }
        let (placement, external_model_opt) = {
            let model = self
                .find_available_runtime_model(model_id)
                .with_context(|| self.explain_unavailable_model(model_id))?;
            let gaming_now = *self.gaming_active.lock();
            let live_free = current_free_vram_mib();
            let placement = self.plan_model_placement_with_vram(&model, live_free, gaming_now);
            let ext_spec = if matches!(placement, PlacementTarget::ExternalRemote { .. }) {
                Some(self.resolve_external_spec(&model)?)
            } else {
                None
            };
            if let Some(f) = flow
                && f.is_level_enabled(LogLevel::Debug)
            {
                f.stage(
                    LogLevel::Debug,
                    "placement",
                    format!(
                        "{model_id} -> {} (free_vram={live_free:?} MiB, soul_capture={soul_capture_active})",
                        placement_log_label(&placement)
                    ),
                );
            }
            (placement, ext_spec)
        };
        if let Some(spec) = external_model_opt {
            let is_stream = payload
                .get("stream")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let started = Instant::now();
            self.set_live_op(Some(format!(
                "ext/{}/{} -> {model_id}",
                spec.provider_name,
                if is_stream { "stream" } else { "chat" }
            )));
            self.emit_live_event(
                "REQ",
                Some(model_id),
                format!(
                    "external({}) {} stream={is_stream}",
                    spec.provider_name, spec.remote_model
                ),
            );
            if self.debug_tx.receiver_count() > 0 {
                let msgs = payload
                    .get("messages")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                self.emit_live_event(
                    "INPUT",
                    Some(model_id),
                    format_debug_input_markdown(
                        &format!("external/{}", spec.provider_name),
                        is_stream,
                        msgs,
                        payload.get("tools"),
                    ),
                );
            }
            let lease = OwnedChatLease {
                _gate: None,
                _inference: Some(OwnedInferenceGuard::new(Arc::clone(self))),
                _ephemeral: None,
            };
            let ext_resp = ExternalProviderClient::chat_completion(
                &self.http,
                &spec,
                payload.clone(),
                is_stream,
                lease,
            )
            .await?;
            return match ext_resp {
                OpenAiChatResponse::Json(mut body) => {
                    if self.debug_tx.receiver_count() > 0 {
                        let (think, out) = extract_debug_think_and_out(&body);
                        if !think.is_empty() {
                            self.emit_live_event("THINK", Some(model_id), think);
                        }
                        if !out.is_empty() {
                            self.emit_live_event("OUT", Some(model_id), out);
                        }
                    }
                    clean_openai_chat_response(&mut body, suppress_thinking);
                    if soul_capture_active {
                        self.process_soul_memories_in_response(model_id, &mut body);
                    }
                    let comp = body
                        .pointer("/usage/completion_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    self.emit_live_event(
                        "DONE",
                        Some(model_id),
                        format!(
                            "external/{} {}ms tokens={comp}",
                            spec.provider_name,
                            started.elapsed().as_millis()
                        ),
                    );
                    self.set_live_op(None);
                    Ok(OpenAiChatResponse::Json(body))
                }
                OpenAiChatResponse::Stream { .. } | OpenAiChatResponse::SseChannel { .. } => {
                    self.emit_live_event(
                        "STREAM",
                        Some(model_id),
                        format!("external/{} SSE active", spec.provider_name),
                    );
                    self.set_live_op(None);
                    Ok(self.tap_sse_stream_for_debug(model_id, started, ext_resp))
                }
                OpenAiChatResponse::UpstreamError { .. } => {
                    self.set_live_op(None);
                    Ok(ext_resp)
                }
            };
        }
        let _model = self
            .find_available_runtime_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?;

        // Get or create per-model semaphore
        let model_gate = self.model_gates
            .entry(model_id.to_string())
            .or_insert_with(|| Arc::new(Semaphore::new(1)))
            .clone();
        let _operation = model_gate.acquire().await.unwrap();
        let inference = OwnedInferenceGuard::new(Arc::clone(self));
        let (port, ephemeral) = self
            .ensure_model_ready_for_placement(model_id, &placement)
            .await?;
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
        if self.debug_tx.receiver_count() > 0 {
            let msgs = payload
                .get("messages")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            self.emit_live_event(
                "INPUT",
                Some(model_id),
                format_debug_input_markdown(
                    &format!("port={port}"),
                    is_stream,
                    msgs,
                    payload.get("tools"),
                ),
            );
        }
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
                self.retry_chat_with_cpu_offload(model_id, &placement, &payload)
                    .await?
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
                self.retry_chat_with_cpu_offload(model_id, &placement, &payload)
                    .await?
            }
            Err(err) => return Err(err.into()),
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("Inference error ({status}): {body}");
        }

        let lease = OwnedChatLease {
            _gate: None,
            _inference: Some(inference),
            _ephemeral: ephemeral,
        };
        if is_stream {
            self.emit_live_event("STREAM", Some(model_id), "SSE stream active");
            self.set_live_op(None);
            Ok(self.tap_sse_stream_for_debug(
                model_id,
                started,
                OpenAiChatResponse::Stream {
                    response: resp,
                    lease,
                },
            ))
        } else {
            let mut body: Value = resp.json().await?;
            body["model"] = json!(model_id);
            if self.debug_tx.receiver_count() > 0 {
                let (think, out) = extract_debug_think_and_out(&body);
                if !think.is_empty() {
                    self.emit_live_event("THINK", Some(model_id), think);
                }
                if !out.is_empty() {
                    self.emit_live_event("OUT", Some(model_id), out);
                }
            }
            clean_openai_chat_response(&mut body, suppress_thinking);
            if soul_capture_active {
                self.process_soul_memories_in_response(model_id, &mut body);
            }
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
        let model_snapshot = self
            .find_available_runtime_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?;
        if model_snapshot.is_external() {
            if !model_snapshot.supports("embeddings") {
                bail!("External model '{model_id}' is not configured for embeddings");
            }
            let spec = self.resolve_external_spec(&model_snapshot)?;
            self.active_inference_count.fetch_add(1, Ordering::SeqCst);
            let _guard = InferenceGuard(self);
            let started = Instant::now();
            self.set_live_op(Some(format!("embed(ext/{}) -> {model_id}", spec.provider_name)));
            self.emit_live_event(
                "EMBED",
                Some(model_id),
                format!("{} input(s) via external({})", inputs.len(), spec.provider_name),
            );
            let res = ExternalProviderClient::embeddings(&self.http, &spec, inputs).await;
            self.emit_live_event(
                "DONE",
                Some(model_id),
                format!("embed external/{} {}ms", spec.provider_name, started.elapsed().as_millis()),
            );
            self.set_live_op(None);
            return res;
        }
        let _cpu_lock = self.cpu_gate.lock().await;
        self.active_inference_count.fetch_add(1, Ordering::SeqCst);
        let _guard = InferenceGuard(self);
        let model = &model_snapshot;
        if model.backend.as_deref().unwrap_or("llama") != "llama"
            || !model.supports("embeddings")
        {
            bail!("Model '{model_id}' is not configured for embeddings");
        }

        let started = Instant::now();
        self.set_live_op(Some(format!("embed(ram) -> {model_id}")));
        self.emit_live_event("EMBED", Some(model_id), format!("{} input(s) on cpu_port={}", inputs.len(), self.cpu_port));
        self.ensure_cpu_model(model_id)?;
        self.wait_server_ready(self.cpu_port, 90).await?;
        let res = match self.post_embeddings(self.cpu_port, inputs).await {
            Ok(body) => Ok(body),
            Err(first_err) => {
                tracing::warn!("RAM embedding request failed ({first_err}); restarting CPU slot");
                self.unload_cpu_model();
                self.ensure_cpu_model(model_id)?;
                self.wait_server_ready(self.cpu_port, 90).await?;
                self.post_embeddings(self.cpu_port, inputs).await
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

    pub async fn openai_embeddings(
        &self,
        model_id: &str,
        inputs: &[String],
        opts: &EmbeddingOptions,
    ) -> Result<Value> {
        self.openai_embeddings_with_flow(model_id, inputs, opts, "runtime/openai_embed")
            .await
    }

    pub async fn openai_embeddings_with_flow(
        &self,
        model_id: &str,
        inputs: &[String],
        opts: &EmbeddingOptions,
        source: &str,
    ) -> Result<Value> {
        let mut flow = FlowTrace::start(
            self.active_logger(),
            source,
            model_id,
            &format!(
                "inputs={}, task_type={:?}, dims={:?}",
                inputs.len(),
                opts.task_type,
                opts.dimensions
            ),
        );
        let prepared = match prepare_embedding_inputs(inputs, opts.task_type.as_deref()) {
            Ok(p) => p,
            Err(err) => {
                flow.fail(&err.to_string());
                return Err(err);
            }
        };
        let mut body = match self.embed_raw(model_id, &prepared).await {
            Ok(b) => b,
            Err(err) => {
                flow.fail(&err.to_string());
                return Err(err);
            }
        };
        body["model"] = json!(model_id);
        let mut out_dims = 0usize;
        if let Some(dim) = opts.dimensions
            && let Some(items) = body.get_mut("data").and_then(Value::as_array_mut)
        {
            for item in items {
                if let Some(arr) = item.get("embedding").and_then(Value::as_array) {
                    let vec: Vec<f32> = arr.iter().filter_map(|n| n.as_f64().map(|v| v as f32)).collect();
                    let truncated = truncate_and_normalize_embedding(vec, Some(dim));
                    out_dims = out_dims.max(truncated.len());
                    item["embedding"] = json!(truncated);
                }
            }
        } else if let Some(first_len) = body
            .pointer("/data/0/embedding")
            .and_then(Value::as_array)
            .map(Vec::len)
        {
            out_dims = first_len;
        }
        flow.finish(&format!("vectors={}, dims={out_dims}", inputs.len()));
        Ok(body)
    }

    pub async fn embed_texts(
        &self,
        model_id: &str,
        inputs: &[String],
        opts: &EmbeddingOptions,
    ) -> Result<Value> {
        self.embed_texts_with_flow(model_id, inputs, opts, "runtime/embed", None)
            .await
    }

    pub async fn embed_texts_with_flow(
        &self,
        model_id: &str,
        inputs: &[String],
        opts: &EmbeddingOptions,
        source: &str,
        outer_flow: Option<&mut FlowTrace>,
    ) -> Result<Value> {
        let mut owned_flow = if outer_flow.is_none() {
            Some(FlowTrace::start(
                self.active_logger(),
                source,
                model_id,
                &format!(
                    "inputs={}, task_type={:?}, dims={:?}",
                    inputs.len(),
                    opts.task_type,
                    opts.dimensions
                ),
            ))
        } else {
            None
        };
        let prepared = match prepare_embedding_inputs(inputs, opts.task_type.as_deref()) {
            Ok(p) => p,
            Err(err) => {
                if let Some(f) = owned_flow.as_mut() {
                    f.fail(&err.to_string());
                }
                return Err(err);
            }
        };
        let body = match self.embed_raw(model_id, &prepared).await {
            Ok(b) => b,
            Err(err) => {
                if let Some(f) = owned_flow.as_mut() {
                    f.fail(&err.to_string());
                }
                return Err(err);
            }
        };
        let vectors = body
            .get("data")
            .and_then(Value::as_array)
            .context("Embedding server returned no data array")?
            .iter()
            .map(|item| {
                let raw = item
                    .get("embedding")
                    .and_then(Value::as_array)
                    .context("Embedding server returned an invalid vector")?
                    .iter()
                    .map(|n| {
                        n.as_f64()
                            .map(|v| v as f32)
                            .context("Embedding vector contains a non-number")
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(truncate_and_normalize_embedding(raw, opts.dimensions))
            })
            .collect::<Result<Vec<_>>>()?;
        let dimensions = vectors.first().map_or(0, Vec::len);
        if let Some(f) = owned_flow.as_mut() {
            f.finish(&format!("vectors={}, dims={dimensions}", vectors.len()));
        }
        Ok(json!({
            "model": model_id,
            "dimensions": dimensions,
            "task_type": opts.task_type,
            "embeddings": vectors
        }))
    }

    pub async fn generate_image(
        &self,
        model_id: &str,
        prompt: &str,
        enhance_prompt: bool,
        width: u32,
        height: u32,
        output_dir: &Path,
        options: &ImageGenerationOptions,
    ) -> Result<ImageGenerationResult> {
        self.generate_image_with_flow(
            model_id,
            prompt,
            enhance_prompt,
            width,
            height,
            output_dir,
            options,
            "runtime/generate_image",
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn generate_image_with_flow(
        &self,
        model_id: &str,
        prompt: &str,
        enhance_prompt: bool,
        width: u32,
        height: u32,
        output_dir: &Path,
        options: &ImageGenerationOptions,
        source: &str,
        outer_flow: Option<&mut FlowTrace>,
    ) -> Result<ImageGenerationResult> {
        let lora_summary = match options.loras.as_deref().filter(|l| !l.is_empty()) {
            Some(l) => l.join(","),
            None => "none".to_string(),
        };
        let mut owned_flow = if outer_flow.is_none() {
            Some(FlowTrace::start(
                self.active_logger(),
                source,
                model_id,
                &format!(
                    "size={width}x{height}, refs={}, init={}, loras=[{lora_summary}], enhance={enhance_prompt}",
                    options.ref_images_base64.len(),
                    options.init_image_base64.is_some()
                ),
            ))
        } else {
            None
        };
        let mut flow_ref = outer_flow.or(owned_flow.as_mut());

        let _operation = self.operation_gate.lock().await;
        self.active_inference_count.fetch_add(1, Ordering::SeqCst);
        let _guard = InferenceGuard(self);
        let ref_count = options.ref_images_base64.len();
        let has_conditioning = ref_count > 0 || options.init_image_base64.is_some();
        self.set_live_op(Some(format!(
            "image_gen ({width}x{height}{}) -> {model_id}",
            if ref_count > 0 {
                format!(" refs={ref_count}")
            } else if options.init_image_base64.is_some() {
                " img2img".to_string()
            } else {
                String::new()
            }
        )));
        self.emit_live_event(
            "IMAGE",
            Some(model_id),
            format!("sd-cli {width}x{height} refs={ref_count}"),
        );
        if self.debug_tx.receiver_count() > 0 {
            let loras_slice = options.loras.as_deref().unwrap_or(&[]);
            let lora_list = if loras_slice.is_empty() {
                "none".to_string()
            } else {
                loras_slice.join(", ")
            };
            self.emit_live_event(
                "INPUT",
                Some(model_id),
                format!(
                    "**Context:** `image[{width}x{height}]` `refs[{ref_count}]` `loras[{}]`\n\n### prompt\n{}\n\n**LoRAs:** `{lora_list}`",
                    loras_slice.len(),
                    prompt.trim()
                ),
            );
        }
        let model = self
            .find_available_runtime_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?;

        // Get or create per-model semaphore
        let model_gate = self.model_gates
            .entry(model_id.to_string())
            .or_insert_with(|| Arc::new(Semaphore::new(1)))
            .clone();
        let _operation = model_gate.acquire().await.unwrap();
        self.active_inference_count.fetch_add(1, Ordering::SeqCst);
        let _guard = InferenceGuard(self);

        if model.backend.as_deref() != Some("stable_diffusion") {
            if let Some(f) = flow_ref.as_deref_mut() {
                f.fail("Model not configured for image generation");
            }
            bail!("Model '{model_id}' is not configured for image generation");
        }
        let encoder_id = model
            .encoder_model_id
            .as_deref()
            .context("Image model has no text encoder configured")?;
        let encoder = self
            .find_runtime_model(encoder_id)
            .with_context(|| self.explain_unavailable_model(encoder_id))?;
        let mut final_prompt = prompt.trim().to_string();
        let mut model_chain = Vec::new();
        if enhance_prompt {
            if let Some(prompt_model_id) = model.prompt_model_id.as_deref() {
                if let Some(prompt_model) = self.find_available_runtime_model(prompt_model_id) {
                    if prompt_model.supports("chat")
                        && (!has_conditioning || prompt_model.supports("vision"))
                    {
                        tracing::info!(
                            "Chaining image request through prompt model '{prompt_model_id}' then '{model_id}'"
                        );
                        if let Some(f) = flow_ref.as_deref_mut() {
                            f.pass(
                                model_id,
                                prompt_model_id,
                                format!("enhance prompt \"{}\"", sanitize_single_line(prompt, 60)),
                            );
                        }
                        let planning_messages = if has_conditioning {
                            let first_img = options
                                .ref_images_base64
                                .first()
                                .or(options.init_image_base64.as_ref())
                                .map(String::as_str)
                                .unwrap_or("");
                            let data_url = if first_img.trim().starts_with("data:") {
                                first_img.trim().to_string()
                            } else {
                                format!("data:image/png;base64,{}", first_img.trim())
                            };
                            vec![
                                json!({
                                    "role": "system",
                                    "content": "Turn the user's edit instruction and reference image into one concise, vivid image-editing prompt for FLUX.1-Kontext-dev. Preserve unchanged subjects, face identity, and composition unless asked to change them. Return only the prompt, with no explanation, preamble, or markdown."
                                }),
                                json!({
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": prompt},
                                        {"type": "image_url", "image_url": {"url": data_url}}
                                    ]
                                }),
                            ]
                        } else {
                            vec![
                                json!({
                                    "role":"system",
                                    "content":"Turn the user's image idea into one concise, vivid image-generation prompt for FLUX.1-Kontext-dev. Preserve the requested subject, action, setting, and style. Add useful composition, lighting, color, and detail. Return only the prompt, with no explanation, preamble, markdown, or analysis. Do not add text or lettering unless requested."
                                }),
                                json!({"role":"user", "content":prompt}),
                            ]
                        };
                        match self
                            .chat_completion_raw(Some(prompt_model_id), planning_messages, 0.5, 384)
                            .await
                        {
                            Ok(response) => {
                                let refined = extract_chat_completion_text(&response);
                                if !refined.is_empty() {
                                    final_prompt = refined;
                                    model_chain.push(prompt_model_id.to_string());
                                    if let Some(f) = flow_ref.as_deref_mut() {
                                        f.return_to(
                                            prompt_model_id,
                                            model_id,
                                            format!("enhanced prompt [{} chars]", final_prompt.len()),
                                        );
                                    }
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
                            "Configured prompt model '{prompt_model_id}' cannot enhance this request; using the original prompt"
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
        let clip_l_path = model
            .clip_l_path
            .as_deref()
            .map(|p| self.resolve_rel_path(p));
        let encoder_mmproj_path = encoder
            .mmproj_path
            .as_deref()
            .map(|p| self.resolve_rel_path(p));
        let lora_dir_path = model
            .lora_dir
            .as_deref()
            .map(|p| self.resolve_rel_path(p));
        for required in [&model_path, &encoder_path, &vae_path] {
            if !required.is_file() {
                bail!("Image generation asset is missing: {}", required.display());
            }
        }
        if let Some(ref mm) = encoder_mmproj_path
            && !mm.is_file()
        {
            bail!("Image encoder mmproj asset is missing: {}", mm.display());
        }
        if let Some(ref clip_l) = clip_l_path
            && !clip_l.is_file()
        {
            bail!("Image generation CLIP-L asset is missing: {}", clip_l.display());
        }
        let mut effective_options = options.clone();
        let req_has_loras = effective_options
            .loras
            .as_ref()
            .is_some_and(|v| !v.is_empty());
        let shared_lora_pool = self.shared_lora_dir();
        let lora_dir_path = lora_dir_path.or_else(|| {
            (req_has_loras && shared_lora_pool.is_dir()).then(|| shared_lora_pool.clone())
        });
        if let Some(ref ldir) = lora_dir_path {
            if let Some(req_loras) = effective_options.loras.as_mut() {
                let mut avail = if ldir.is_dir() {
                    list_available_loras_in_dir(ldir)
                } else {
                    Vec::new()
                };
                for tag in req_loras.iter_mut() {
                    let normalized = parse_lora_tag_entry(tag)?;
                    let (target, weight_opt) = split_lora_target_and_weight(&normalized);
                    let mut matched_stem = avail
                        .iter()
                        .find(|(n, _)| n == target)
                        .map(|(n, _)| n.clone());
                    if matched_stem.is_none()
                        && shared_lora_pool.is_dir()
                        && shared_lora_pool != *ldir
                        && let Some(shared_file) = Self::find_lora_file_in_dir(&shared_lora_pool, target)
                    {
                        self.verify_lora_compatible_for_model(&model, target, Some(&shared_file))?;
                        std::fs::create_dir_all(ldir)?;
                        if let Some(fname) = shared_file.file_name() {
                            let link_dest = ldir.join(fname);
                            if !link_dest.exists() {
                                #[cfg(unix)]
                                let _ = std::os::unix::fs::symlink(&shared_file, &link_dest);
                                #[cfg(not(unix))]
                                let _ = std::fs::copy(&shared_file, &link_dest);
                            }
                            avail = list_available_loras_in_dir(ldir);
                            matched_stem = avail.iter().find(|(n, _)| n == target).map(|(n, _)| n.clone());
                        }
                    }
                    if let Some(stem) = matched_stem {
                        let lora_file = Self::find_lora_file_in_dir(ldir, &stem);
                        self.verify_lora_compatible_for_model(&model, &stem, lora_file.as_deref())?;
                        *tag = normalized;
                        continue;
                    }
                    let is_hf_spec = target.contains('/')
                        || target.starts_with("http://")
                        || target.starts_with("https://");
                    let in_minmap = crate::hf_minmap::load_hf_minmap(&self.root_dir)
                        .ok()
                        .and_then(|map| crate::hf_minmap::find_minmap_entry(&map, target).cloned())
                        .is_some_and(|e| e.kind.eq_ignore_ascii_case("lora"));
                    if in_minmap || is_hf_spec {
                        std::fs::create_dir_all(ldir)?;
                        tracing::info!("Lazy-pulling requested LoRA '{target}' from Hugging Face");
                        self.emit_live_event(
                            "PULL_LORA",
                            Some(model_id),
                            format!("Downloading LoRA '{target}' from Hugging Face"),
                        );
                        let pulled = crate::hf_minmap::pull_from_minmap_or_hf(
                            &self.root_dir,
                            &self.config_path_snapshot(),
                            crate::hf_minmap::HfPullOptions {
                                target: target.to_string(),
                                kind: Some("lora".to_string()),
                                ..Default::default()
                            },
                        )
                        .await?;
                        let pulled_path = self.resolve_rel_path(&pulled.local_path);
                        self.verify_lora_compatible_for_model(
                            &model,
                            &pulled.id,
                            pulled_path.is_file().then_some(pulled_path.as_path()),
                        )?;
                        let pulled_cfg = self.config_path_snapshot();
                        let _ = self.reload_brain_config(&pulled_cfg);
                        if shared_lora_pool != *ldir
                            && pulled_path.is_file()
                            && let Some(fname) = pulled_path.file_name()
                        {
                            let link_dest = ldir.join(fname);
                            if !link_dest.exists() {
                                #[cfg(unix)]
                                let _ = std::os::unix::fs::symlink(&pulled_path, &link_dest);
                                #[cfg(not(unix))]
                                let _ = std::fs::copy(&pulled_path, &link_dest);
                            }
                        }
                        avail = list_available_loras_in_dir(ldir);
                        let resolved = match weight_opt {
                            Some(w) => format!("{}:{w}", pulled.id),
                            None => pulled.id,
                        };
                        *tag = parse_lora_tag_entry(&resolved)?;
                    } else {
                        if !ldir.is_dir() {
                            bail!("Image generation LoRA directory is missing: {}", ldir.display());
                        }
                        let avail_names: Vec<&str> = avail.iter().map(|(n, _)| n.as_str()).collect();
                        bail!(
                            "Requested LoRA '{target}' not found in {}. Available: {}",
                            ldir.display(),
                            if avail_names.is_empty() {
                                "none".to_string()
                            } else {
                                avail_names.join(", ")
                            }
                        );
                    }
                }
            } else if !ldir.is_dir() {
                bail!("Image generation LoRA directory is missing: {}", ldir.display());
            }
        } else if let Some(req_loras) = effective_options.loras.as_deref()
            && !req_loras.is_empty()
        {
            bail!("Model '{model_id}' does not configure a 'lora_dir'");
        }
        let bin = self.stable_diffusion_cli_bin();
        if !bin.is_file() {
            bail!("stable-diffusion.cpp CLI not found at {}", bin.display());
        }
        let persist = self.save_media_to_disk();
        let scratch_dir = if persist {
            output_dir.to_path_buf()
        } else {
            self.ram_scratch_dir(
                output_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("generated"),
            )
        };
        std::fs::create_dir_all(&scratch_dir)?;
        static IMAGE_SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        let sequence = IMAGE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%S%.3fZ").to_string();
        let output_path = scratch_dir.join(format!("aieco-image-{stamp}-{sequence}.png"));

        let mut _temp_guard = TempFilesGuard(Vec::new());
        if !persist {
            _temp_guard.0.push(output_path.clone());
        }
        let mut ref_paths = Vec::with_capacity(options.ref_images_base64.len());
        for (idx, b64) in options.ref_images_base64.iter().enumerate() {
            let ref_path = scratch_dir.join(format!(".tmp-ref-{stamp}-{sequence}-{idx}.png"));
            write_temp_png_from_base64(b64, &ref_path)?;
            ref_paths.push(ref_path.display().to_string());
            _temp_guard.0.push(ref_path);
        }
        let init_path_string = if let Some(init_b64) = options.init_image_base64.as_deref() {
            let init_path = scratch_dir.join(format!(".tmp-init-{stamp}-{sequence}.png"));
            write_temp_png_from_base64(init_b64, &init_path)?;
            let s = init_path.display().to_string();
            _temp_guard.0.push(init_path);
            Some(s)
        } else {
            None
        };
        let mask_path_string = if let Some(mask_b64) = options.mask_image_base64.as_deref() {
            let mask_path = scratch_dir.join(format!(".tmp-mask-{stamp}-{sequence}.png"));
            write_temp_png_from_base64(mask_b64, &mask_path)?;
            let s = mask_path.display().to_string();
            _temp_guard.0.push(mask_path);
            Some(s)
        } else {
            None
        };
        let ctrl_path_string = if let Some(ctrl_b64) = options.control_image_base64.as_deref() {
            let ctrl_path = scratch_dir.join(format!(".tmp-ctrl-{stamp}-{sequence}.png"));
            write_temp_png_from_base64(ctrl_b64, &ctrl_path)?;
            let s = ctrl_path.display().to_string();
            _temp_guard.0.push(ctrl_path);
            Some(s)
        } else {
            None
        };

        let prompt = final_prompt;
        let bin_dir = bin.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        let model_path_string = model_path.display().to_string();
        let encoder_path_string = encoder_path.display().to_string();
        let encoder_mmproj_string = encoder_mmproj_path.as_ref().map(|p| p.display().to_string());
        let vae_path_string = vae_path.display().to_string();
        let clip_l_path_string = clip_l_path.as_ref().map(|p| p.display().to_string());
        let lora_dir_string = lora_dir_path.as_ref().map(|p| p.display().to_string());
        let output_path_string = output_path.display().to_string();
        let threads = self.hardware.optimal_threads.max(1).to_string();
        let external_primary =
            self.gpu_proc.lock().is_none() && is_local_port_alive(self.primary_port);
        let sd_args = build_sd_image_gen_args(
            &model_path_string,
            &encoder_path_string,
            encoder_mmproj_string.as_deref(),
            &vae_path_string,
            clip_l_path_string.as_deref(),
            lora_dir_string.as_deref(),
            model.default_loras.as_deref(),
            model.architecture.as_deref(),
            encoder.architecture.as_deref(),
            &prompt,
            width,
            height,
            &threads,
            external_primary,
            &ref_paths,
            init_path_string.as_deref(),
            mask_path_string.as_deref(),
            ctrl_path_string.as_deref(),
            &effective_options,
            &output_path_string,
        )?;

        self.unload_gpu_slots();
        let command_result = tokio::task::spawn_blocking(move || {
            let mut command = Command::new(&bin);
            command.args(&sd_args);
            let output = command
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
        let restore = if self.always_load_when_idle && !*self.gaming_active.lock() {
            self.ensure_gpu_model(&self.primary_model_id())
        } else {
            Ok(())
        };
        let persisted_path = if persist { Some(output_path) } else { None };
        let storage_desc = persisted_path
            .as_ref()
            .map(|p| format!("file={}", p.display()))
            .unwrap_or_else(|| "ram-only".to_string());
        self.emit_live_event(
            "DONE",
            Some(&model.id),
            if let Some(ref p) = persisted_path {
                format!("image saved {}", p.display())
            } else {
                "image held in RAM (zero disk write)".to_string()
            },
        );
        self.set_live_op(None);
        if let Err(error) = restore {
            tracing::warn!("Could not restore primary model after image generation: {error}");
        }
        let bytes = match command_result {
            Ok(b) => b,
            Err(err) => {
                if let Some(f) = flow_ref.as_deref_mut() {
                    f.fail(&err.to_string());
                }
                return Err(err);
            }
        };
        if let Some(f) = owned_flow.as_mut() {
            f.finish(&format!("{width}x{height}, bytes={}, {storage_desc}", bytes.len()));
        }
        Ok(ImageGenerationResult {
            output_path: persisted_path,
            bytes,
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
        self.upscale_image_with_flow(
            model_id,
            image_base64,
            target_8k,
            repeats,
            tile_size,
            output_dir,
            "runtime/upscale",
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn upscale_image_with_flow(
        &self,
        model_id: &str,
        image_base64: &str,
        target_8k: bool,
        repeats: u32,
        tile_size: u32,
        output_dir: &Path,
        source: &str,
        outer_flow: Option<&mut FlowTrace>,
    ) -> Result<ImageUpscaleResult> {
        let mut owned_flow = if outer_flow.is_none() {
            Some(FlowTrace::start(
                self.active_logger(),
                source,
                model_id,
                &format!("repeats={repeats}, tile={tile_size}, target_8k={target_8k}"),
            ))
        } else {
            None
        };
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
            .find_available_runtime_model(model_id)
            .with_context(|| self.explain_unavailable_model(model_id))?;

        // Get or create per-model semaphore
        let model_gate = self.model_gates
            .entry(model_id.to_string())
            .or_insert_with(|| Arc::new(Semaphore::new(1)))
            .clone();
        let _operation2 = model_gate.acquire().await.unwrap();
        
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

        let persist = self.save_media_to_disk();
        let scratch_dir = if persist {
            output_dir.to_path_buf()
        } else {
            self.ram_scratch_dir(
                output_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("upscaled"),
            )
        };
        std::fs::create_dir_all(&scratch_dir)?;
        static UPSCALE_SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        let sequence = UPSCALE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%S%.3fZ").to_string();
        let temp_input_path = scratch_dir.join(format!(".tmp-upscale-in-{stamp}-{sequence}.png"));
        let output_path = scratch_dir.join(format!("aieco-upscale-{stamp}-{sequence}.png"));
        let mut _temp_guard = TempFilesGuard(vec![temp_input_path.clone()]);
        if !persist {
            _temp_guard.0.push(output_path.clone());
        }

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
            self.gpu_proc.lock().is_none() && is_local_port_alive(self.primary_port);

        self.unload_gpu_slots();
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
            } else {
                command
                    .arg("--offload-to-cpu")
                    .arg("--max-vram")
                    .arg("5");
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

        let restore = if self.always_load_when_idle && !*self.gaming_active.lock() {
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
        let persisted_path = if persist { Some(output_path) } else { None };
        let storage_desc = persisted_path
            .as_ref()
            .map(|p| format!("file={}", p.display()))
            .unwrap_or_else(|| "ram-only".to_string());
        if let Some(f) = owned_flow.as_mut() {
            f.finish(&format!(
                "{input_width}x{input_height} -> {output_width}x{output_height}, {storage_desc}"
            ));
        }
        Ok(ImageUpscaleResult {
            output_path: persisted_path,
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
        image_mime: &str,
        image_base64: &str,
        options: &OnnxTaskOptions,
    ) -> Result<Value> {
        self.run_onnx_task_with_flow(
            model_id,
            task,
            image_mime,
            image_base64,
            options,
            "runtime/onnx",
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn run_onnx_task_with_flow(
        &self,
        model_id: &str,
        task: &str,
        _image_mime: &str,
        image_base64: &str,
        options: &OnnxTaskOptions,
        source: &str,
        outer_flow: Option<&mut FlowTrace>,
    ) -> Result<Value> {
        let mut owned_flow = if outer_flow.is_none() {
            Some(FlowTrace::start(
                self.active_logger(),
                source,
                model_id,
                &format!("task={task}"),
            ))
        } else {
            None
        };
        // ONNX runs on CPU with cached sessions; do not block behind GPU operation_gate.
        self.active_inference_count.fetch_add(1, Ordering::SeqCst);
        let _guard = InferenceGuard(self);
        let started = Instant::now();
        self.set_live_op(Some(format!("onnx:{task} -> {model_id}")));
        self.emit_live_event("ONNX", Some(model_id), format!("task={task}"));
        let model = self
            .find_available_runtime_model(model_id)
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
        let task_owned = task.to_string();
        let image_base64 = image_base64.to_string();
        let options = options.clone();
        let threads = self.hardware.optimal_threads.max(1);
        let run_res = tokio::task::spawn_blocking(move || {
            crate::onnx::run(
                &model_path,
                &runtime_library,
                &model_id,
                &task_owned,
                &image_base64,
                &options,
                threads,
            )
        })
        .await
        .context("ONNX inference task failed")
        .and_then(|r| r);
        let result = match run_res {
            Ok(v) => v,
            Err(err) => {
                if let Some(f) = owned_flow.as_mut() {
                    f.fail(&err.to_string());
                }
                return Err(err);
            }
        };
        self.emit_live_event("DONE", None, format!("onnx {}ms", started.elapsed().as_millis()));
        self.set_live_op(None);
        if let Some(f) = owned_flow.as_mut() {
            let extra = if task == "segment" || task == "segmentation" {
                format!(
                    "task={task}, instances={}",
                    result.get("instance_count").and_then(Value::as_u64).unwrap_or(0)
                )
            } else {
                format!(
                    "task={task}, dim={}",
                    result
                        .get("dimensions")
                        .or_else(|| result.get("dim"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                )
            };
            f.finish(&extra);
        }
        Ok(result)
    }

    /// Resolves a peer model by exact ID or by capability alias (e.g. "ocr", "thinking").
    pub fn resolve_brain_target_id(&self, target: &str) -> Option<String> {
        let trimmed = target.trim();
        if let Some(m) = self.find_available_runtime_model(trimmed) {
            return Some(m.id);
        }
        if let Ok(id) = self.default_model_for_capability(trimmed) {
            return Some(id);
        }
        if let Some(manifest_model) = self.find_model(trimmed)
            && let Some(caps) = manifest_model.capabilities.as_deref()
        {
            for cap in caps {
                if let Ok(id) = self.default_model_for_capability(cap) {
                    return Some(id);
                }
            }
        }
        None
    }

    /// Returns a machine-readable JSON topology of the tightly coupled local brain:
    /// host hardware envelope + every available model's features, power footprint, and parameters.
    pub fn brain_topology_json(&self) -> Value {
        let gpus: Vec<Value> = self
            .hardware
            .gpus
            .iter()
            .map(|g| {
                json!({
                    "name": g.name,
                    "vram_total_mib": g.vram_total_mib,
                    "vram_free_mib": g.vram_free_mib,
                    "vendor": g.vendor,
                })
            })
            .collect();
        let models: Vec<Value> = self
            .available_runtime_models()
            .into_iter()
            .map(|m| {
                let caps = m.capabilities.as_deref().unwrap_or(&[]);
                let backend = m.backend.as_deref().unwrap_or("llama");
                json!({
                    "id": m.id,
                    "is_primary": m.id == self.primary_model_id(),
                    "backend": backend,
                    "provider": m.provider,
                    "remote_model": m.remote_model,
                    "architecture": m.architecture,
                    "purpose": m.purpose,
                    "capabilities": caps,
                    "power": {
                        "device": m.device,
                        "size_mib": m.size_mib,
                        "estimated_vram_mib": m.estimated_vram_mib,
                        "estimated_ram_mib": m.estimated_ram_mib,
                        "gpu_layers": m.gpu_layers,
                        "context_limit": m.context_limit,
                        "recommended_ctx": m.recommended_ctx,
                    },
                    "parameters": model_delegation_param_spec(backend, caps),
                })
            })
            .collect();
        let brain_cfg = self.brain_config();
        json!({
            "brain_enabled": brain_cfg.enabled,
            "coupled_brain": brain_cfg.enabled && brain_cfg.internal_brain,
            "soul_enabled": self.soul_enabled(),
            "soul_path": self.resolved_soul_path(),
            "soul_memories_count": self.soul_memories().len(),
            "modules": brain_cfg,
            "primary_model": self.primary_model_id(),
            "hardware": {
                "cpu_brand": self.hardware.cpu_brand,
                "cpu_cores": self.hardware.physical_cores,
                "cpu_threads": self.hardware.logical_threads,
                "optimal_threads": self.hardware.optimal_threads,
                "ram_total_mib": self.hardware.ram_total_mib,
                "gpus": gpus,
            },
            "models": models,
            "loras": self.all_available_loras_json(),
        })
    }

    pub fn shared_lora_dir(&self) -> PathBuf {
        self.root_dir.join("models/utils/image_gen/loras")
    }

    pub fn shared_lora_dir_for_arch(&self, architecture: &str) -> PathBuf {
        let arch_normalized = crate::hf_minmap::normalize_arch_family(architecture);
        match arch_normalized.as_str() {
            "qwen_image" => self.root_dir.join("models/utils/image_gen/loras"),
            "flux" | "flux_kontext" => self.root_dir.join("models/utils/flux/loras"),
            "sdxl" => self.root_dir.join("models/utils/sdxl/loras"),
            "sd3" => self.root_dir.join("models/utils/sd3/loras"),
            "sd15" => self.root_dir.join("models/utils/sd15/loras"),
            "llama" | "qwen3" | "qwen3vl" | "qwen2vl" | "nomic-bert" => self.root_dir.join("models/utils/llama/loras"),
            "onnx" | "cpsam" | "dinov2" => self.root_dir.join("models/utils/onnx/loras"),
            "esrgan" => self.root_dir.join("models/utils/upscale/loras"),
            _ => self.root_dir.join("models/utils/loras"),
        }
    }

    fn find_lora_file_in_dir(dir: &Path, stem: &str) -> Option<PathBuf> {
        ["safetensors", "gguf", "pt", "bin"]
            .iter()
            .map(|ext| dir.join(format!("{stem}.{ext}")))
            .find(|p| p.is_file())
    }

    fn resolve_lora_meta(
        &self,
        stem: &str,
        file_path: Option<&Path>,
        minmap_opt: Option<&crate::hf_minmap::HfMinmapFile>,
    ) -> (Vec<String>, Vec<String>, Option<String>, Option<String>, Vec<String>, bool) {
        let mut arches: Vec<String> = Vec::new();
        let mut explicit_models: Vec<String> = Vec::new();
        let mut purpose: Option<String> = None;
        let mut trigger: Option<String> = None;
        let mut capabilities: Vec<String> = Vec::new();
        let mut shared_flag = true;

        if let Some(p) = file_path
            && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            && let Ok(insp) = crate::hf_minmap::inspect_local_safetensors_lora(p)
            && !insp.compatible_architectures.is_empty()
        {
            arches = insp.compatible_architectures;
        }
        if let Some(reg) = self.dynamic_loras.read().get(stem).cloned() {
            if arches.is_empty() {
                arches = reg.compatible_architectures;
            }
            if explicit_models.is_empty() {
                explicit_models = reg.compatible_models;
            }
            purpose = purpose.or(reg.purpose);
            trigger = trigger.or(reg.trigger);
            if capabilities.is_empty() {
                capabilities = reg.capabilities;
            }
            shared_flag = reg.shared;
        }
        if let Some(map) = minmap_opt
            && let Some(entry) = crate::hf_minmap::find_minmap_entry(map, stem)
            && entry.kind.eq_ignore_ascii_case("lora")
        {
            if arches.is_empty()
                && let Some(ref ea) = entry.compatible_architectures
            {
                arches = ea.clone();
            }
            if explicit_models.is_empty()
                && let Some(ref em) = entry.compatible_models
            {
                explicit_models = em.clone();
            }
            purpose = purpose.or_else(|| entry.purpose.clone());
            trigger = trigger.or_else(|| entry.trigger.clone());
            if capabilities.is_empty()
                && let Some(ref ec) = entry.capabilities
            {
                capabilities = ec.clone();
            }
            shared_flag = entry.shared;
        }
        (arches, explicit_models, purpose, trigger, capabilities, shared_flag)
    }

    fn is_lora_compatible_with_model(
        &self,
        model: &ManifestModel,
        arches: &[String],
        explicit_models: &[String],
    ) -> bool {
        let backend = model.backend.as_deref().unwrap_or("llama");
        let supports_lora = match backend {
            "stable_diffusion" => model.supports("image_generation") || model.supports("image_editing") || model.supports("upscale"),
            "llama" | "llama_ocr2" => model.supports("chat") || model.supports("embeddings") || model.supports("vision") || model.supports("ocr"),
            "onnx" => model.supports("segmentation") || model.supports("visual_features"),
            _ => false,
        };
        if !supports_lora {
            return false;
        }
        if !explicit_models.is_empty() && explicit_models.iter().any(|id| id == &model.id) {
            return true;
        }
        if !arches.is_empty() {
            let eff_arch = model.architecture.as_deref().unwrap_or(&model.id);
            return crate::hf_minmap::architectures_compatible(arches, Some(eff_arch));
        }
        true
    }

    pub fn verify_lora_compatible_for_model(
        &self,
        model: &ManifestModel,
        stem: &str,
        file_path: Option<&Path>,
    ) -> Result<()> {
        let map = crate::hf_minmap::load_hf_minmap(&self.root_dir).ok();
        let (arches, explicit_models, ..) =
            self.resolve_lora_meta(stem, file_path, map.as_ref());
        if !self.is_lora_compatible_with_model(model, &arches, &explicit_models) {
            bail!(
                "LoRA '{stem}' targets architectures [{}], which is NOT supported by model '{}' (architecture: '{}').",
                arches.join(", "),
                model.id,
                model.architecture.as_deref().unwrap_or("unknown")
            );
        }
        Ok(())
    }

    pub fn available_loras_for(&self, model: &ManifestModel) -> Vec<(String, u64)> {
        // Support LoRAs for all model types that can use them
        let backend = model.backend.as_deref().unwrap_or("llama");
        let supports_lora = match backend {
            "stable_diffusion" => model.supports("image_generation") || model.supports("image_editing") || model.supports("upscale"),
            "llama" | "llama_ocr2" => model.supports("chat") || model.supports("embeddings") || model.supports("vision") || model.supports("ocr"),
            "onnx" => model.supports("segmentation") || model.supports("visual_features"),
            _ => false,
        };
        if !supports_lora {
            return Vec::new();
        }
        let map = crate::hf_minmap::load_hf_minmap(&self.root_dir).ok();
        let mut search_dirs = Vec::new();
        if let Some(ref ldir) = model.lora_dir {
            search_dirs.push(self.resolve_rel_path(ldir));
        }
        // Add per-architecture shared LoRA pool
        if let Some(ref arch) = model.architecture {
            let arch_shared = self.shared_lora_dir_for_arch(arch);
            if arch_shared.is_dir() && !search_dirs.iter().any(|d| d == &arch_shared) {
                search_dirs.push(arch_shared);
            }
        }
        // Also check generic shared lora dir
        let generic_shared = self.root_dir.join("models/utils/loras");
        if generic_shared.is_dir() && !search_dirs.iter().any(|d| d == &generic_shared) {
            search_dirs.push(generic_shared);
        }
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for dir in search_dirs {
            for (name, size) in list_available_loras_in_dir(&dir) {
                if !seen.insert(name.clone()) {
                    continue;
                }
                let file_path = Self::find_lora_file_in_dir(&dir, &name);
                let (arches, explicit_models, ..) =
                    self.resolve_lora_meta(&name, file_path.as_deref(), map.as_ref());
                if self.is_lora_compatible_with_model(model, &arches, &explicit_models) {
                    out.push((name, size));
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    pub fn all_available_loras_json(&self) -> Value {
        let map = crate::hf_minmap::load_hf_minmap(&self.root_dir).ok();
        // Include ALL models that can use LoRAs
        let lora_models: Vec<ManifestModel> = self
            .available_runtime_models()
            .into_iter()
            .filter(|m| {
                let backend = m.backend.as_deref().unwrap_or("llama");
                match backend {
                    "stable_diffusion" => m.supports("image_generation") || m.supports("image_editing") || m.supports("upscale"),
                    "llama" | "llama_ocr2" => m.supports("chat") || m.supports("embeddings") || m.supports("vision") || m.supports("ocr"),
                    "onnx" => m.supports("segmentation") || m.supports("visual_features"),
                    _ => false,
                }
            })
            .collect();
        let mut seen_paths = std::collections::BTreeMap::<String, (PathBuf, u64)>::new();
        let mut dirs = Vec::new();
        // Add per-architecture shared LoRA pools
        for m in &lora_models {
            if let Some(ref arch) = m.architecture {
                let arch_shared = self.shared_lora_dir_for_arch(arch);
                if arch_shared.is_dir() && !dirs.iter().any(|d| d == &arch_shared) {
                    dirs.push(arch_shared);
                }
            }
        }
        // Also add model-specific lora_dir
        for m in &lora_models {
            if let Some(ref ldir) = m.lora_dir {
                let p = self.resolve_rel_path(ldir);
                if p.is_dir() && !dirs.iter().any(|d| d == &p) {
                    dirs.push(p);
                }
            }
        }
        // Generic shared
        let generic_shared = self.root_dir.join("models/utils/loras");
        if generic_shared.is_dir() && !dirs.iter().any(|d| d == &generic_shared) {
            dirs.push(generic_shared);
        }
        for dir in dirs {
            for (name, size) in list_available_loras_in_dir(&dir) {
                if !seen_paths.contains_key(&name)
                    && let Some(fp) = Self::find_lora_file_in_dir(&dir, &name)
                {
                    seen_paths.insert(name, (fp, size));
                }
            }
        }

        let mut list = Vec::new();
        for (name, (fp, size_bytes)) in seen_paths {
            let (arches, explicit_models, purpose, trigger, capabilities, shared_flag) =
                self.resolve_lora_meta(&name, Some(&fp), map.as_ref());
            let mut compat_models = Vec::new();
            let mut default_loaded = false;
            for m in &lora_models {
                if !self.is_lora_compatible_with_model(m, &arches, &explicit_models) {
                    continue;
                }
                compat_models.push(m.id.clone());
                if m.default_loras
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .any(|s| s.split(':').next().unwrap_or("").trim() == name)
                {
                    default_loaded = true;
                }
            }
            if compat_models.is_empty() {
                continue;
            }
            let primary_model = compat_models[0].clone();
            let is_shared = shared_flag || compat_models.len() > 1;
            list.push(json!({
                "name": name,
                "model": primary_model,
                "compatible_models": compat_models,
                "compatible_architectures": arches,
                "shared": is_shared,
                "usable": true,
                "size_mib": (size_bytes as f64) / (1024.0 * 1024.0),
                "default_loaded": default_loaded,
                "purpose": purpose,
                "trigger": trigger,
                "capabilities": capabilities,
            }));
        }
        Value::Array(list)
    }

    /// Applies `disable_thinking` / `thinking` / `reasoning_effort` / `concise` controls in-place for direct non-HTTP callers.
    pub fn normalize_chat_controls(&self, model: &ManifestModel, payload: &mut Value) {
        let Some(obj) = payload.as_object_mut() else {
            return;
        };
        let effort_suppress = obj
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .or_else(|| obj.get("reasoning").and_then(|r| r.get("effort")).and_then(Value::as_str))
            .map(|s| s.trim().to_ascii_lowercase())
            .and_then(|level| match level.as_str() {
                "none" | "minimal" | "off" | "disabled" => Some(true),
                "low" | "medium" | "high" | "xhigh" | "on" => Some(false),
                _ => None,
            });
        let suppress = obj
            .remove("disable_thinking")
            .and_then(|v| v.as_bool())
            .or_else(|| obj.remove("thinking").and_then(|v| v.as_bool()).map(|v| !v))
            .or_else(|| obj.remove("think").and_then(|v| v.as_bool()).map(|v| !v))
            .or_else(|| {
                obj.get("chat_template_kwargs")
                    .and_then(|k| k.get("enable_thinking"))
                    .and_then(Value::as_bool)
                    .map(|v| !v)
            })
            .or_else(|| {
                obj.get("reasoning")
                    .and_then(|r| r.get("enabled"))
                    .and_then(Value::as_bool)
                    .map(|v| !v)
            })
            .or(effort_suppress)
            .unwrap_or(self.disable_thinking);
        let concise = obj
            .remove("concise")
            .and_then(|v| v.as_bool())
            .unwrap_or(self.concise_responses);
        obj.insert("_aieco_suppress_thinking".to_string(), json!(suppress));
        let is_ocr = model.backend.as_deref() == Some("llama_ocr2");
        if !is_ocr {
            let is_thinking = model.is_thinking_model();
            let (top_p, min_p, repeat_penalty, presence_penalty, frequency_penalty) =
                if is_thinking {
                    (0.95, 0.0, 1.05, 0.0, 0.0)
                } else {
                    (0.90, 0.05, 1.08, 0.1, 0.05)
                };
            obj.entry("top_p".to_string())
                .or_insert_with(|| json!(top_p));
            obj.entry("min_p".to_string())
                .or_insert_with(|| json!(min_p));
            obj.entry("repeat_penalty".to_string())
                .or_insert_with(|| json!(repeat_penalty));
            obj.entry("repeat_last_n".to_string())
                .or_insert_with(|| json!(128));
            obj.entry("presence_penalty".to_string())
                .or_insert_with(|| json!(presence_penalty));
            obj.entry("frequency_penalty".to_string())
                .or_insert_with(|| json!(frequency_penalty));
        }
        if let Some(msgs) = obj.get_mut("messages").and_then(Value::as_array_mut) {
            apply_concise_and_thinking_controls(
                msgs,
                model.is_thinking_model(),
                suppress,
                concise && !is_ocr,
            );
        }
    }

    /// Builds a tightly-coupled system prompt describing the host hardware envelope, this model's
    /// own profile, and every peer model's capabilities, power/VRAM/RAM footprint, and parameters
    /// so all models operate together as a single unified brain.
    pub fn build_internal_brain_prompt(&self, current_model_id: &str) -> String {
        self.build_internal_brain_prompt_scoped(current_model_id, None)
    }

    pub fn build_internal_brain_prompt_scoped(
        &self,
        current_model_id: &str,
        allowed_models: Option<&[String]>,
    ) -> String {
        let primary_id = self.primary_model_id();
        let self_entry = self
            .find_available_runtime_model(current_model_id)
            .map(|m| {
                format_model_mini_line(
                    &m,
                    m.id == primary_id,
                    self.available_loras_for(&m).len(),
                )
            })
            .unwrap_or_else(|| format!("{current_model_id}(active)"));

        let mut peer_summaries = Vec::new();
        for m in self.available_runtime_models() {
            if m.id == current_model_id {
                continue;
            }
            if let Some(allowed) = allowed_models
                && !allowed.iter().any(|a| a == &m.id)
            {
                continue;
            }
            let caps = m.capabilities.as_deref().unwrap_or(&[]);
            if caps.len() == 1 && matches!(caps[0].as_str(), "text_encoder" | "vae") {
                continue;
            }
            let cap_s = if caps.is_empty() {
                "chat".to_string()
            } else {
                caps.join(",")
            };
            if m.is_external() {
                let prov = m.provider.as_deref().unwrap_or("api");
                peer_summaries.push(format!("{}({cap_s}|external({prov}))", m.id));
            } else {
                peer_summaries.push(format!("{}({cap_s})", m.id));
            }
        }

        let peers_line = if peer_summaries.is_empty() {
            "none".to_string()
        } else {
            peer_summaries.join(", ")
        };

        [
            "[AIECO_INTERNAL_BRAIN]".to_string(),
            format!("Self: {self_entry} | Primary: {primary_id} | Peers: {peers_line}"),
            format!("Internal peer calls run ONLY in-process via <aieco_delegate> (never via external agent tools). Never call Self ({current_model_id})."),
            "Run peers (output ONLY tags, no prose): <aieco_delegate>{\"model\":\"<peer_id>\",\"prompt\":\"<task>\"}</aieco_delegate> or JSON array for parallel.".to_string(),
            "Inspect peer specs/LoRAs: <aieco_delegate>{\"inspect\":[\"<id>\"]}</aieco_delegate> | KNN Recall: <aieco_recall>{\"query\":\"<name>\"}</aieco_recall>".to_string(),
            "[/AIECO_INTERNAL_BRAIN]".to_string(),
        ]
        .join("\n")
    }

    /// On-demand KNN recall across soul memories, peer models/LoRAs, and hardware self-state.
    pub fn recall_knowledge(
        &self,
        caller_id: &str,
        queries: &[String],
        allowed_models: Option<&[String]>,
    ) -> String {
        let memories = self.soul_memories();
        let avail = self.available_runtime_models();
        let in_scope = |m: &ManifestModel| {
            m.id != caller_id
                && allowed_models
                    .is_none_or(|list| list.iter().any(|allowed| allowed == &m.id))
        };

        let mut sections = Vec::new();
        for raw_q in queries {
            let q = raw_q.trim();
            if q.is_empty() {
                continue;
            }
            let mut hits = Vec::new();

            // 1. KNN search over Soul episodic memories (and reinforce recalled hits)
            let mut recalled_notes = Vec::new();
            for (score, entry) in knn_recall_memories(&memories, q, 5) {
                recalled_notes.push(entry.note.clone());
                hits.push(format!(
                    "- memory({:.2}) [{} | {}]: {}",
                    score, entry.kind, entry.model, entry.note
                ));
            }
            if !recalled_notes.is_empty() {
                reinforce_soul_memories(&self.soul_memory_path, &recalled_notes);
            }

            // 2. KNN search over peer models & compatible LoRAs
            let mut model_hits: Vec<(f32, String)> = Vec::new();
            for m in avail.iter().filter(|m| in_scope(m)) {
                let caps = m.capabilities.as_deref().unwrap_or(&[]).join(" ");
                let loras = self.available_loras_for(m);
                let lora_names: Vec<&str> = loras.iter().map(|(n, _)| n.as_str()).collect();
                let doc = format!(
                    "{} {} {} {}",
                    m.id,
                    caps,
                    m.purpose.as_deref().unwrap_or(""),
                    lora_names.join(" ")
                );
                let score = lexical_knn_score(q, &doc);
                if score > 0.08 {
                    let lora_info = if lora_names.is_empty() {
                        String::new()
                    } else {
                        format!(" | loras=[{}]", lora_names.join(", "))
                    };
                    model_hits.push((
                        score,
                        format!(
                            "- peer({:.2}) {} [{}]: {}{}",
                            score,
                            m.id,
                            m.capabilities.as_deref().unwrap_or(&[]).join(","),
                            m.purpose.as_deref().unwrap_or("specialist"),
                            lora_info
                        ),
                    ));
                }
            }
            model_hits.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for (_, line) in model_hits.into_iter().take(4) {
                hits.push(line);
            }

            // 3. Hardware / self-state if asked
            let ql = q.to_ascii_lowercase();
            if ["hardware", "gpu", "vram", "ram", "cpu", "state", "self", "system"]
                .iter()
                .any(|kw| ql.contains(kw))
            {
                hits.push(format!("- self_state: {}", self.build_self_state_summary(caller_id)));
            }

            if hits.is_empty() {
                sections.push(format!("[AIECO_RECALL query=\"{q}\"]No matching memory or tool.[/AIECO_RECALL]"));
            } else {
                sections.push(format!(
                    "[AIECO_RECALL query=\"{q}\"]\n{}\n[/AIECO_RECALL]",
                    hits.join("\n")
                ));
            }
        }
        sections.join("\n")
    }

    /// Returns full on-demand details (params, purpose, hardware, compatible/shared LoRAs + triggers)
    /// for requested peer models `(p1, p2, ...)` when a model asks via `{"inspect":["p1","p2"]}`.
    pub fn inspect_peers_details(
        &self,
        caller_id: &str,
        targets: &[String],
        allowed_models: Option<&[String]>,
    ) -> String {
        let gpu_summary = self
            .hardware
            .gpus
            .first()
            .map(|g| format!("{} ({} MiB VRAM)", g.name, g.vram_total_mib))
            .unwrap_or_else(|| "CPU-only".to_string());
        let avail = self.available_runtime_models();
        let in_scope = |m: &ManifestModel| {
            m.id != caller_id
                && allowed_models
                    .is_none_or(|list| list.iter().any(|allowed| allowed == &m.id))
        };

        let want_all = targets.is_empty()
            || targets
                .iter()
                .any(|t| matches!(t.trim(), "*" | "all" | "ALL"));

        let mut selected: Vec<ManifestModel> = Vec::new();
        let mut unresolved: Vec<String> = Vec::new();

        if want_all {
            selected.extend(avail.iter().filter(|m| in_scope(m)).cloned());
        } else {
            for raw in targets {
                let t = raw.trim();
                if t.is_empty() {
                    continue;
                }
                let matched = self
                    .resolve_brain_target_id(t)
                    .and_then(|id| avail.iter().find(|m| m.id == id && in_scope(m)).cloned());
                if let Some(m) = matched {
                    if !selected.iter().any(|existing| existing.id == m.id) {
                        selected.push(m);
                    }
                } else {
                    unresolved.push(t.to_string());
                }
            }
        }

        let map = crate::hf_minmap::load_hf_minmap(&self.root_dir).ok();
        let mut lines = vec![format!(
            "[AIECO_PEER_DETAILS caller=\"{caller_id}\" gpu=\"{gpu_summary}\" ram_mib={} threads={}]",
            self.hardware.ram_total_mib, self.hardware.optimal_threads
        )];

        for m in &selected {
            lines.push(format_model_brain_line(m));
            let loras = self.available_loras_for(m);
            if !loras.is_empty() {
                lines.push(format!(
                    "  ↳ Usable/Shared LoRAs for {} (NOT loaded by default; load via \"loras\": [\"<name>:<weight>\"], or hf_minmap alias / HF 'owner/repo'):",
                    m.id
                ));
                for (name, _) in loras {
                    let fp = m
                        .lora_dir
                        .as_deref()
                        .and_then(|d| Self::find_lora_file_in_dir(&self.resolve_rel_path(d), &name))
                        .or_else(|| {
                            if let Some(ref arch) = m.architecture {
                                Self::find_lora_file_in_dir(&self.shared_lora_dir_for_arch(arch), &name)
                            } else {
                                Self::find_lora_file_in_dir(&self.shared_lora_dir(), &name)
                            }
                        });
                    let (arches, _, purpose, trigger, capabilities, shared) =
                        self.resolve_lora_meta(&name, fp.as_deref(), map.as_ref());
                    let mut tags = Vec::new();
                    if shared {
                        tags.push("shared".to_string());
                    }
                    if !arches.is_empty() {
                        tags.push(format!("arch={}", arches.join("/")));
                    }
                    if !capabilities.is_empty() {
                        tags.push(format!("caps={}", capabilities.join(",")));
                    }
                    let trig_txt = trigger
                        .as_deref()
                        .map(|t| format!(" | trigger=\"{t}\""))
                        .unwrap_or_default();
                    let purp_txt = purpose
                        .as_deref()
                        .map(|p| format!(" — {p}"))
                        .unwrap_or_default();
                    lines.push(format!("    * {name} [{}]{trig_txt}{purp_txt}", tags.join(" ")));
                }
            }
        }
        if !unresolved.is_empty() {
            lines.push(format!(
                "Unavailable/out-of-scope peers: {}",
                unresolved.join(", ")
            ));
        }
        lines.push(
            "RAM placeholders: \"$prev\" (latest text), \"$image\" (image bytes), \"$mask\" (binary mask -> inpaint mask_image + init_image:\"$image\"), \"$instances\", \"$text\". Respond directly or issue <aieco_delegate>{\"model\":...,\"prompt\":...}</aieco_delegate>."
                .to_string(),
        );
        lines.push("[/AIECO_PEER_DETAILS]".to_string());
        lines.join("\n")
    }

    /// Executes an internal model-to-model delegation directly in-process via `ModelSupervisor`.
    #[allow(clippy::too_many_arguments)]
    async fn execute_internal_delegation(
        self: &Arc<Self>,
        target_id: &str,
        caller_id: &str,
        req: &InternalDelegationRequest,
        conversation_messages: &[Value],
        suppress_thinking: bool,
        soul_active: bool,
        caller_allowed_models: Option<&[String]>,
        remaining_hops: usize,
        flow: &mut FlowTrace,
        exchange: &mut DelegationExchangeState,
    ) -> Result<String> {
        let hop_started = Instant::now();
        let model = self
            .find_available_runtime_model(target_id)
            .with_context(|| self.explain_unavailable_model(target_id))?;
        let backend = model.backend.as_deref().unwrap_or("llama");

        if matches!(backend, "llama" | "llama_ocr2" | "external")
            && (model.supports("chat") || model.supports("ocr"))
        {
            let prompt_text = req
                .prompt
                .as_deref()
                .map(|s| substitute_prev_placeholder(s, exchange))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "Assist with the user's request.".to_string());

            let mut img_urls = Vec::new();
            if let Some(imgs) = req.images.as_ref() {
                for raw in imgs {
                    if let Some((mime, b64)) = self.resolve_single_image_ref(raw, exchange)? {
                        img_urls.push(format!("data:{mime};base64,{b64}"));
                    }
                }
            }
            if img_urls.is_empty()
                && let Some((mime, b64)) =
                    self.resolve_delegation_image_with_exchange(req, exchange, conversation_messages)?
            {
                img_urls.push(format!("data:{mime};base64,{b64}"));
            }
            let user_content = if !img_urls.is_empty() && (model.supports("vision") || model.supports("ocr")) {
                let mut parts = vec![json!({"type": "text", "text": prompt_text})];
                for url in img_urls {
                    parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                }
                json!(parts)
            } else {
                json!(prompt_text)
            };

            let mut target_messages = Vec::new();
            if let Some(sys) = req.system.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                target_messages.push(json!({"role": "system", "content": sys}));
            }
            target_messages.push(json!({"role": "user", "content": user_content}));

            let nested_allowed: Vec<String> = self
                .available_runtime_models()
                .into_iter()
                .filter(|m| m.id != model.id && m.id != caller_id)
                .filter(|m| {
                    caller_allowed_models
                        .is_none_or(|list| list.iter().any(|allowed| allowed == &m.id))
                })
                .map(|m| m.id.clone())
                .collect();
            let allow_nested_brain = remaining_hops > 0
                && self.brain_config().internal_brain
                && !nested_allowed.is_empty()
                && backend != "llama_ocr2";

            let effective_suppress = req
                .disable_thinking
                .or_else(|| {
                    req.reasoning_effort
                        .as_deref()
                        .map(|e| matches!(e.trim().to_ascii_lowercase().as_str(), "none" | "minimal" | "off" | "disabled"))
                })
                .unwrap_or(suppress_thinking);
            apply_concise_and_thinking_controls(
                &mut target_messages,
                model.is_thinking_model(),
                effective_suppress,
                false,
            );
            let mut target_payload = json!({
                "model": model.id,
                "messages": target_messages,
                "stream": false,
                "internal_brain": allow_nested_brain,
                "soul": soul_active,
                "_aieco_source": format!("delegation:{caller_id}->{}", model.id),
                "_aieco_suppress_thinking": effective_suppress,
            });
            if allow_nested_brain {
                target_payload["allowed_models"] = json!(nested_allowed);
                target_payload["max_hops"] = json!(remaining_hops);
            }
            if let Some(ref fmt) = req.response_format {
                target_payload["response_format"] = fmt.clone();
            }
            if let Some(ref effort) = req.reasoning_effort {
                target_payload["reasoning_effort"] = json!(effort);
            }
            if let Some(temp) = req.temperature {
                target_payload["temperature"] = json!(temp);
            }
            if let Some(max_tok) = req.max_tokens {
                target_payload["max_tokens"] = json!(max_tok);
            }
            let chat_res = if allow_nested_brain {
                Box::pin(self.openai_chat_completions(&model.id, target_payload)).await?
            } else {
                if soul_active {
                    let soul_block = self.build_soul_prompt_block(&model.id);
                    if let Some(Value::Array(msgs)) = target_payload.get_mut("messages") {
                        let updated = inject_soul_system_prompt(std::mem::take(msgs), &soul_block);
                        *msgs = updated;
                    }
                } else {
                    target_payload["_aieco_suppress_soul"] = json!(true);
                }
                if let Some(Value::Array(msgs)) = target_payload.get_mut("messages") {
                    let peer_prompt = self.build_internal_brain_prompt_scoped(&model.id, caller_allowed_models);
                    *msgs = inject_internal_brain_system_prompt(std::mem::take(msgs), &peer_prompt);
                }
                self.run_single_chat_completion_with_flow(&model.id, &mut target_payload, Some(flow))
                    .await?
            };
            return match chat_res {
                OpenAiChatResponse::Json(body) => {
                    let text = extract_chat_completion_text(&body);
                    exchange.last_text = Some(text.clone());
                    exchange.last_text_model = Some(model.id.clone());
                    flow.return_to(
                        &model.id,
                        caller_id,
                        format!(
                            "{} chars -> $prev ({}ms)",
                            text.len(),
                            hop_started.elapsed().as_millis()
                        ),
                    );
                    Ok(text)
                }
                OpenAiChatResponse::UpstreamError { status, body } => {
                    bail!("Target model '{}' returned {status}: {body}", model.id);
                }
                OpenAiChatResponse::Stream { .. } | OpenAiChatResponse::SseChannel { .. } => {
                    bail!("Unexpected stream response in internal delegation");
                }
            };
        }

        if model.supports("embeddings") {
            let inputs: Vec<String> = if let Some(list) = req.inputs.as_ref().filter(|v| !v.is_empty()) {
                list.iter()
                    .map(|s| substitute_prev_placeholder(s, exchange))
                    .collect()
            } else if let Some(prompt) = req.prompt.as_deref().filter(|s| !s.trim().is_empty()) {
                vec![substitute_prev_placeholder(prompt, exchange).trim().to_string()]
            } else if let Some(prev) = exchange.last_text.as_deref().filter(|s| !s.trim().is_empty()) {
                vec![prev.to_string()]
            } else {
                bail!("Embeddings delegation requires 'inputs' or 'prompt'");
            };
            let emb_opts = EmbeddingOptions {
                dimensions: req.dimensions,
                task_type: req.task_type.clone(),
            };
            let res = self
                .embed_texts_with_flow(&model.id, &inputs, &emb_opts, "delegation", Some(flow))
                .await?;
            if let Some(arr) = res.get("embeddings").and_then(Value::as_array) {
                exchange.last_embeddings = Some(
                    arr.iter()
                        .map(|row| {
                            row.as_array()
                                .map(|nums| nums.iter().filter_map(|v| v.as_f64().map(|n| n as f32)).collect())
                                .unwrap_or_default()
                        })
                        .collect(),
                );
            }
            let summary = summarize_embeddings_for_brain(&res);
            exchange.last_text = Some(summary.clone());
            exchange.last_text_model = Some(model.id.clone());
            flow.return_to(
                &model.id,
                caller_id,
                format!(
                    "{} embeddings ({}ms)",
                    inputs.len(),
                    hop_started.elapsed().as_millis()
                ),
            );
            return Ok(summary);
        }

        if model.supports("image_generation") {
            let prompt = req
                .prompt
                .as_deref()
                .map(|s| substitute_prev_placeholder(s, exchange))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .context("Image generation delegation requires 'prompt'")?;
            let width = req.width.unwrap_or(512);
            let height = req.height.unwrap_or(512);
            let mut ref_images_base64 = Vec::new();
            if let Some(refs) = req.ref_images.as_ref() {
                for raw in refs {
                    if let Some((_, b64)) = self.resolve_single_image_ref(raw, exchange)? {
                        ref_images_base64.push(b64);
                    }
                }
            }
            let init_image_base64 = match req.init_image.as_deref() {
                Some(raw) => self.resolve_single_image_ref(raw, exchange)?.map(|(_, b)| b),
                None => None,
            };
            let mask_image_base64 = match req.mask_image.as_deref() {
                Some(raw) => self.resolve_single_image_ref(raw, exchange)?.map(|(_, b)| b),
                None => None,
            };
            let control_image_base64 = match req.control_image.as_deref() {
                Some(raw) => self.resolve_single_image_ref(raw, exchange)?.map(|(_, b)| b),
                None => None,
            };
            if ref_images_base64.is_empty()
                && init_image_base64.is_none()
                && (req.image_base64.is_some() || req.image_path.is_some())
                && let Some((_, b64)) =
                    self.resolve_delegation_image_with_exchange(req, exchange, conversation_messages)?
            {
                ref_images_base64.push(b64);
            }
            let loras = parse_lora_list_value(req.loras.as_ref())?;
            let opts = ImageGenerationOptions {
                ref_images_base64,
                init_image_base64,
                strength: req.strength,
                steps: req.steps,
                cfg_scale: req.cfg_scale,
                guidance: req.guidance,
                sampling_method: req.sampling_method.clone(),
                scheduler: req.scheduler.clone(),
                vae_tiling: req.vae_tiling,
                seed: req.seed,
                negative_prompt: req.negative_prompt.clone(),
                mask_image_base64,
                control_image_base64,
                control_strength: req.control_strength,
                control_type: None,
                control_net_path: None,
                loras,
            };
            let enhance = req.enhance_prompt.unwrap_or_else(|| {
                opts.ref_images_base64.is_empty() && opts.init_image_base64.is_none()
            });
            let out_dir = self.media_output_dir("generated");
            let res = self
                .generate_image_with_flow(
                    &model.id,
                    &prompt,
                    enhance,
                    width,
                    height,
                    &out_dir,
                    &opts,
                    "delegation",
                    Some(flow),
                )
                .await?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(&res.bytes);
            let path_str = res
                .output_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| format!("ram://{}/generated_image", model.id));
            exchange.record_image(
                &model.id,
                "generated_image",
                res.output_path.clone(),
                "image/png",
                b64,
                true,
            );
            exchange.last_text = Some(path_str.clone());
            exchange.last_text_model = Some(model.id.clone());
            flow.return_to(
                &model.id,
                caller_id,
                format!(
                    "generated_image {width}x{height} [{path_str}] ({}ms)",
                    hop_started.elapsed().as_millis()
                ),
            );
            return Ok(json!({
                "output_path": res.output_path,
                "bytes": res.bytes.len(),
                "stored_in": if res.output_path.is_some() { "disk" } else { "ram" },
                "model_chain": res.model_chain,
            })
            .to_string());
        }

        if model.supports("image_upscale") || model.supports("upscale") {
            let (_, image_b64) = self
                .resolve_delegation_image_with_exchange(req, exchange, conversation_messages)?
                .context("Upscale delegation requires 'image_base64', 'image_path', '$image', '$prev', or a prior image")?;
            let scale = req.scale.unwrap_or(4);
            let target_8k = req.target_8k.unwrap_or(scale >= 8);
            let repeats = req.repeats.unwrap_or(1).clamp(1, 2);
            let tile_size = req.tile_size.unwrap_or(256);
            let out_dir = self.media_output_dir("upscaled");
            let res = self
                .upscale_image_with_flow(
                    &model.id,
                    &image_b64,
                    target_8k,
                    repeats,
                    tile_size,
                    &out_dir,
                    "delegation",
                    Some(flow),
                )
                .await?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(&res.bytes);
            let path_str = res
                .output_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| format!("ram://{}/upscaled_image", model.id));
            exchange.record_image(
                &model.id,
                "upscaled_image",
                res.output_path.clone(),
                "image/png",
                b64,
                true,
            );
            exchange.last_text = Some(path_str.clone());
            exchange.last_text_model = Some(model.id.clone());
            flow.return_to(
                &model.id,
                caller_id,
                format!(
                    "upscaled_image {}x{} [{path_str}] ({}ms)",
                    res.output_width,
                    res.output_height,
                    hop_started.elapsed().as_millis()
                ),
            );
            return Ok(json!({
                "output_path": res.output_path,
                "input_size": [res.input_width, res.input_height],
                "output_size": [res.output_width, res.output_height],
                "bytes": res.bytes.len(),
                "stored_in": if res.output_path.is_some() { "disk" } else { "ram" },
            })
            .to_string());
        }

        if backend == "onnx" {
            let (mime, image_b64) = self
                .resolve_delegation_image_with_exchange(req, exchange, conversation_messages)?
                .context("ONNX vision delegation requires 'image_base64', 'image_path', '$prev', or a prior image")?;
            let task = if model.supports("segmentation") {
                "segmentation"
            } else {
                "visual_features"
            };
            let onnx_opts = OnnxTaskOptions {
                point: req.point.map(|p| (p[0], p[1])),
                cellprob_threshold: req.cellprob_threshold,
                flow_threshold: req.flow_threshold,
                min_size: req.min_size,
                include_flows: req.include_flows.unwrap_or(false),
                include_patches: req.include_patches.unwrap_or(false),
                image_size: req.image_size,
            };
            let res = self
                .run_onnx_task_with_flow(
                    &model.id,
                    task,
                    &mime,
                    &image_b64,
                    &onnx_opts,
                    "delegation",
                    Some(flow),
                )
                .await?;
            let summary = if task == "segmentation" {
                self.summarize_segmentation_for_brain(&model.id, &res, exchange)?
            } else {
                let (feat_summary, feat_vec) =
                    summarize_features_for_brain(&res, exchange.last_visual_features.as_deref());
                if feat_vec.is_some() {
                    exchange.last_visual_features = feat_vec;
                }
                feat_summary
            };
            exchange.last_text = Some(summary.clone());
            exchange.last_text_model = Some(model.id.clone());
            flow.return_to(
                &model.id,
                caller_id,
                format!(
                    "onnx {task} ({}ms)",
                    hop_started.elapsed().as_millis()
                ),
            );
            return Ok(summary);
        }

        bail!(
            "Model '{}' (backend={backend}) does not have an internal delegation handler",
            model.id
        );
    }

    fn resolve_single_image_ref(
        &self,
        raw_ref: &str,
        exchange: &DelegationExchangeState,
    ) -> Result<Option<(String, String)>> {
        let trimmed = raw_ref.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        if trimmed == "$mask" || trimmed == "{mask}" {
            if let (Some(mime), Some(b64)) = (
                exchange.last_mask_mime.as_deref(),
                exchange.last_mask_base64.as_deref(),
            ) {
                return Ok(Some((mime.to_string(), b64.to_string())));
            }
        }
        if trimmed == "$instances" || trimmed == "{instances}" {
            if let (Some(mime), Some(b64)) = (
                exchange.last_instances_mime.as_deref(),
                exchange.last_instances_base64.as_deref(),
            ) {
                return Ok(Some((mime.to_string(), b64.to_string())));
            }
        }
        if trimmed == "$prev" || trimmed == "{prev}" || trimmed == "$image" || trimmed == "{image}" {
            if let (Some(mime), Some(b64)) = (
                exchange.last_image_mime.as_deref(),
                exchange.last_image_base64.as_deref(),
            ) {
                return Ok(Some((mime.to_string(), b64.to_string())));
            }
            if let (Some(mime), Some(b64)) = (
                exchange.last_mask_mime.as_deref(),
                exchange.last_mask_base64.as_deref(),
            ) {
                return Ok(Some((mime.to_string(), b64.to_string())));
            }
            return Ok(None);
        }
        if let Some((mime, b64)) = split_data_url(trimmed) {
            return Ok(Some((mime.to_string(), b64.to_string())));
        }
        let candidate = self.resolve_rel_path(trimmed);
        if candidate.is_file() {
            let bytes = std::fs::read(&candidate).with_context(|| {
                format!("Failed to read delegation image '{}'", candidate.display())
            })?;
            let mime = match candidate.extension().and_then(|e| e.to_str()).unwrap_or("") {
                "jpg" | "jpeg" => "image/jpeg",
                "webp" => "image/webp",
                _ => "image/png",
            };
            return Ok(Some((
                mime.to_string(),
                base64::engine::general_purpose::STANDARD.encode(bytes),
            )));
        }
        Ok(Some(("image/png".to_string(), trimmed.to_string())))
    }

    fn resolve_delegation_image_with_exchange(
        &self,
        req: &InternalDelegationRequest,
        exchange: &DelegationExchangeState,
        conversation_messages: &[Value],
    ) -> Result<Option<(String, String)>> {
        if let Some(raw) = req.image_base64.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            return self.resolve_single_image_ref(raw, exchange);
        }
        if let Some(path_str) = req.image_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if path_str == "$prev" || path_str == "{prev}" {
                if let (Some(mime), Some(b64)) = (
                    exchange.last_image_mime.as_deref(),
                    exchange.last_image_base64.as_deref(),
                ) {
                    return Ok(Some((mime.to_string(), b64.to_string())));
                }
            } else {
                let path = self.resolve_rel_path(path_str);
                let bytes = std::fs::read(&path).with_context(|| {
                    format!("Failed to read delegation image '{}'", path.display())
                })?;
                let mime = match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
                    "jpg" | "jpeg" => "image/jpeg",
                    "webp" => "image/webp",
                    _ => "image/png",
                };
                return Ok(Some((
                    mime.to_string(),
                    base64::engine::general_purpose::STANDARD.encode(bytes),
                )));
            }
        }
        if let (Some(mime), Some(b64)) = (
            exchange.last_image_mime.as_deref(),
            exchange.last_image_base64.as_deref(),
        ) {
            return Ok(Some((mime.to_string(), b64.to_string())));
        }
        Ok(self
            .resolve_delegation_image_base64(req, conversation_messages)?
            .map(|(m, b)| (m.into_owned(), b.into_owned())))
    }

    fn summarize_segmentation_for_brain(
        &self,
        model_id: &str,
        res: &Value,
        exchange: &mut DelegationExchangeState,
    ) -> Result<String> {
        let persist = self.save_media_to_disk();
        let out_dir = if persist {
            let dir = self.media_output_dir("generated");
            std::fs::create_dir_all(&dir)?;
            Some(dir)
        } else {
            None
        };
        static SEG_SEQ: AtomicUsize = AtomicUsize::new(0);
        let seq = SEG_SEQ.fetch_add(1, Ordering::Relaxed);
        let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%S%.3fZ");

        let mut summary = res.clone();
        if let Some(obj) = summary.as_object_mut() {
            if let Some(mask_b64) = obj.remove("mask_png_base64").and_then(|v| v.as_str().map(str::to_string))
                && let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(&mask_b64)
            {
                let persisted = if let Some(ref dir) = out_dir {
                    let mask_path = dir.join(format!("aieco-seg-mask-{stamp}-{seq}.png"));
                    std::fs::write(&mask_path, &bytes)?;
                    obj.insert("mask_path".to_string(), json!(mask_path));
                    Some(mask_path)
                } else {
                    None
                };
                exchange.record_mask_or_instances(
                    model_id,
                    "segmentation_mask",
                    persisted,
                    "image/png",
                    mask_b64,
                    false,
                );
            }
            if let Some(inst_b64) = obj
                .remove("instance_mask_png_base64")
                .and_then(|v| v.as_str().map(str::to_string))
                && let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(&inst_b64)
            {
                let persisted = if let Some(ref dir) = out_dir {
                    let inst_path = dir.join(format!("aieco-seg-instances-{stamp}-{seq}.png"));
                    std::fs::write(&inst_path, &bytes)?;
                    obj.insert("instance_mask_path".to_string(), json!(inst_path));
                    Some(inst_path)
                } else {
                    None
                };
                exchange.record_mask_or_instances(
                    model_id,
                    "segmentation_instances",
                    persisted,
                    "image/png",
                    inst_b64,
                    true,
                );
            }
            obj.insert("stored_in".to_string(), json!(if persist { "disk" } else { "ram" }));
            if let Some(emb) = obj.remove("embedding").and_then(|v| v.as_array().map(|a| a.len())) {
                obj.insert("embedding_dims".to_string(), json!(emb));
            }
            obj.remove("cellprob");
        }
        Ok(serde_json::to_string(&summary)?)
    }

    fn resolve_delegation_image_base64<'a>(
        &self,
        req: &'a InternalDelegationRequest,
        conversation_messages: &'a [Value],
    ) -> Result<Option<(Cow<'a, str>, Cow<'a, str>)>> {
        if let Some(raw) = req.image_base64.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if let Some((mime, b64)) = split_data_url(raw) {
                return Ok(Some((Cow::Borrowed(mime), Cow::Borrowed(b64))));
            }
            return Ok(Some((Cow::Borrowed("image/png"), Cow::Borrowed(raw))));
        }
        if let Some(path_str) = req.image_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let path = self.resolve_rel_path(path_str);
            let bytes = std::fs::read(&path)
                .with_context(|| format!("Failed to read delegation image '{}'", path.display()))?;
            let mime = match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
                "jpg" | "jpeg" => "image/jpeg",
                "webp" => "image/webp",
                _ => "image/png",
            };
            let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
            return Ok(Some((Cow::Borrowed(mime), Cow::Owned(b64))));
        }
        Ok(extract_latest_image_from_messages(conversation_messages)
            .map(|(m, b)| (Cow::Borrowed(m), Cow::Borrowed(b))))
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
fn strip_delegation_tags(text: &str) -> String {
    let mut out = text.to_string();
    while let Some(start) = out.find("<aieco_delegate>") {
        let rest = &out[start + "<aieco_delegate>".len()..];
        if let Some(end_rel) = rest.find("</aieco_delegate>") {
            let end = start + "<aieco_delegate>".len() + end_rel + "</aieco_delegate>".len();
            out.replace_range(start..end, "");
        } else {
            out.truncate(start);
            break;
        }
    }
    out.trim().to_string()
}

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

fn strip_aieco_injected_blocks(text: &str) -> (usize, String) {
    let mut cleaned = text.to_string();
    let mut aieco_chars = 0usize;
    for (open, close) in [
        ("[AIECO_SOUL]", "[/AIECO_SOUL]"),
        ("[AIECO_INTERNAL_BRAIN]", "[/AIECO_INTERNAL_BRAIN]"),
    ] {
        while let Some(start) = cleaned.find(open) {
            let after = &cleaned[start + open.len()..];
            if let Some(end_rel) = after.find(close) {
                let end = start + open.len() + end_rel + close.len();
                aieco_chars += cleaned[start..end].chars().count();
                cleaned.replace_range(start..end, "");
            } else {
                aieco_chars += cleaned[start..].chars().count();
                cleaned.truncate(start);
                break;
            }
        }
    }
    (aieco_chars, cleaned.trim().to_string())
}

fn format_debug_input_markdown(
    _source: &str,
    _is_stream: bool,
    messages: &[Value],
    tools: Option<&Value>,
) -> String {
    let mut brain_chars = 0usize;
    let mut system_chars = 0usize;
    let mut input_chars = 0usize;
    let mut visible_msgs: Vec<(&str, String)> = Vec::new();

    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("unknown");
        let content_str = match msg.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => {
                let mut joined = Vec::new();
                for p in parts {
                    let ptype = p.get("type").and_then(Value::as_str).unwrap_or("");
                    if ptype == "text" {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            joined.push(t.to_string());
                        }
                    } else if ptype == "image_url" || ptype == "input_image" {
                        joined.push("`[image attachment]`".to_string());
                    } else {
                        joined.push(format!("`[{ptype}]`"));
                    }
                }
                joined.join("\n")
            }
            Some(other) => other.to_string(),
            None => String::new(),
        };
        if role == "system" {
            let (injected, user_sys) = strip_aieco_injected_blocks(&content_str);
            brain_chars += injected;
            if !user_sys.is_empty() {
                system_chars += user_sys.chars().count();
                visible_msgs.push(("system", user_sys));
            }
            continue;
        }
        let body = content_str.trim().to_string();
        if !body.is_empty() {
            input_chars += body.chars().count();
            visible_msgs.push((role, body));
        }
    }

    let mut ctx_parts = vec![format!("`input[{input_chars}]`")];
    if system_chars > 0 {
        ctx_parts.push(format!("`system[{system_chars}]`"));
    }
    if brain_chars > 0 {
        ctx_parts.push(format!("`brain[{brain_chars}]`"));
    }
    let tool_count = tools.and_then(Value::as_array).map_or(0, Vec::len);
    if tool_count > 0 {
        ctx_parts.push(format!("`tools[{tool_count}]`"));
    }

    let mut out = format!("**Context:** {}\n\n", ctx_parts.join(" "));
    for (role, body) in visible_msgs {
        out.push_str(&format!("### {role}\n{body}\n\n"));
    }
    out.trim_end().to_string()
}

fn split_think_and_output(content: &str, reasoning: Option<&str>) -> (String, String) {
    let mut think_parts: Vec<String> = Vec::new();
    if let Some(r) = reasoning.map(str::trim).filter(|s| !s.is_empty()) {
        think_parts.push(r.to_string());
    }
    let mut out_buf = String::new();
    let mut rest = content;
    while let Some(start) = rest.find("<think>") {
        out_buf.push_str(&rest[..start]);
        let after_open = &rest[start + "<think>".len()..];
        if let Some(end) = after_open.find("</think>") {
            let t = after_open[..end].trim();
            if !t.is_empty() {
                think_parts.push(t.to_string());
            }
            rest = &after_open[end + "</think>".len()..];
        } else {
            let t = after_open.trim();
            if !t.is_empty() {
                think_parts.push(t.to_string());
            }
            rest = "";
            break;
        }
    }
    out_buf.push_str(rest);
    (think_parts.join("\n\n"), out_buf.trim().to_string())
}

fn extract_debug_think_and_out(body: &Value) -> (String, String) {
    let content = body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or("");
    let reasoning = body
        .pointer("/choices/0/message/reasoning_content")
        .and_then(Value::as_str);
    let (think, mut out) = split_think_and_output(content, reasoning);
    if let Some(tool_calls) = body
        .pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
        && !tool_calls.is_empty()
    {
        let mut tc_md = String::new();
        for tc in tool_calls {
            let name = tc
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or("tool");
            let args = tc
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}");
            tc_md.push_str(&format!("\n\n**Tool Call:** `{name}`\n```json\n{args}\n```"));
        }
        out.push_str(&tc_md);
    }
    (think, out.trim().to_string())
}

#[derive(Default)]
struct SseThinkTagSplitter {
    in_think: bool,
    pending: String,
}

impl SseThinkTagSplitter {
    fn push(&mut self, chunk: &str) -> (String, String) {
        self.pending.push_str(chunk);
        let mut think_out = String::new();
        let mut text_out = String::new();
        loop {
            if self.in_think {
                if let Some(end) = self.pending.find("</think>") {
                    think_out.push_str(&self.pending[..end]);
                    self.pending.drain(..end + "</think>".len());
                    self.in_think = false;
                } else {
                    let keep = suffix_tag_overlap(&self.pending, "</think>");
                    let emit_len = self.pending.len().saturating_sub(keep);
                    if emit_len > 0 {
                        think_out.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
            } else if let Some(start) = self.pending.find("<think>") {
                text_out.push_str(&self.pending[..start]);
                self.pending.drain(..start + "<think>".len());
                self.in_think = true;
            } else {
                let keep = suffix_tag_overlap(&self.pending, "<think>");
                let emit_len = self.pending.len().saturating_sub(keep);
                if emit_len > 0 {
                    text_out.push_str(&self.pending[..emit_len]);
                    self.pending.drain(..emit_len);
                }
                break;
            }
        }
        (think_out, text_out)
    }
}

fn suffix_tag_overlap(buf: &str, tag: &str) -> usize {
    let max_k = buf.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if buf.is_char_boundary(buf.len() - k) && buf.ends_with(&tag[..k]) {
            return k;
        }
    }
    0
}

fn emit_debug_ts(
    tx: &broadcast::Sender<LiveDebugEvent>,
    kind: &str,
    model: &str,
    detail: String,
) {
    if detail.is_empty() {
        return;
    }
    let _ = tx.send(LiveDebugEvent {
        ts: chrono::Local::now().format("%H:%M:%S%.3f").to_string(),
        kind: kind.to_string(),
        model: Some(model.to_string()),
        detail,
    });
}

fn parse_sse_bytes_for_debug(
    debug_tx: &broadcast::Sender<LiveDebugEvent>,
    model: &str,
    sse_buf: &mut String,
    splitter: &mut SseThinkTagSplitter,
    comp_tokens: &mut Option<u64>,
    chunk: &[u8],
) {
    sse_buf.push_str(&String::from_utf8_lossy(chunk));
    while let Some(pos) = sse_buf.find('\n') {
        let line = sse_buf[..pos].trim_end_matches('\r').trim().to_string();
        sse_buf.drain(..=pos);
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let trimmed = data.trim();
        if trimmed == "[DONE]" || trimmed.is_empty() {
            continue;
        }
        let Ok(parsed) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if let Some(tokens) = parsed.pointer("/usage/completion_tokens").and_then(Value::as_u64) {
            *comp_tokens = Some(tokens);
        }
        if let Some(delta) = parsed.pointer("/choices/0/delta") {
            if let Some(r) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str)
            {
                emit_debug_ts(debug_tx, "THINK_DELTA", model, r.to_string());
            }
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                let (think_part, out_part) = splitter.push(c);
                emit_debug_ts(debug_tx, "THINK_DELTA", model, think_part);
                emit_debug_ts(debug_tx, "OUT_DELTA", model, out_part);
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    let name = tc.pointer("/function/name").and_then(Value::as_str);
                    let args = tc.pointer("/function/arguments").and_then(Value::as_str);
                    if let Some(n) = name {
                        emit_debug_ts(debug_tx, "OUT_DELTA", model, format!("\n`[tool:{n}]` "));
                    }
                    if let Some(a) = args {
                        emit_debug_ts(debug_tx, "OUT_DELTA", model, a.to_string());
                    }
                }
            }
        }
    }
}

fn flush_sse_debug_done(
    debug_tx: &broadcast::Sender<LiveDebugEvent>,
    model: &str,
    started: Instant,
    comp_tokens: Option<u64>,
) {
    let ms = started.elapsed().as_millis();
    let detail = match comp_tokens {
        Some(t) => format!("stream {ms}ms tokens={t}"),
        None => format!("stream {ms}ms"),
    };
    emit_debug_ts(debug_tx, "DONE", model, detail);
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
        let mut gpu_hw = dummy_hardware();
        gpu_hw.gpus.push(crate::hardware::GpuDevice {
            index: 0,
            name: "Test GPU 6GB".to_string(),
            vendor: crate::hardware::GpuVendor::NvidiaCuda,
            vram_total_mib: 5816,
            vram_free_mib: 5000,
        });
        let sup = ModelSupervisor::load(root.path.clone(), &EngineConfig::default(), gpu_hw)
            .unwrap();
        assert_eq!(
            sup.default_model_for_capability("upscale").unwrap(),
            "ultrasharp_upscale"
        );
    }

    #[test]
    fn internal_brain_parses_delegation_and_builds_catalog() {
        assert!(parse_internal_delegations("Hello, world!").is_none());
        let parsed = parse_internal_delegations(
            r#"<aieco_delegate>{"model":"qwen3_vl_8b_thinking","prompt":"Solve deeply"}</aieco_delegate>"#,
        )
        .unwrap();
        assert_eq!(parsed[0].model, "qwen3_vl_8b_thinking");
        assert_eq!(parsed[0].prompt.as_deref(), Some("Solve deeply"));

        let root = TempRoot::new("internal-brain");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.touch("models/thinking.gguf");
        root.touch("models/qwen_edit.gguf");
        root.touch("runtimes/stable-diffusion.cpp/sd-cli");
        root.touch("models/vl.gguf");
        root.touch("models/qwen_vae.safetensors");
        root.touch("models/loras/qwen-edit-skin.safetensors");
        root.touch("models/loras/Qwen-Edit-Relight.safetensors");
        root.write(
            "models/manifest.toml",
            r#"
[[models]]
id = "primary"
path = "models/primary.gguf"
capabilities = ["chat"]

[[models]]
id = "thinking"
path = "models/thinking.gguf"
purpose = "Deep reasoning"
capabilities = ["chat", "thinking"]

[[models]]
id = "vl_enc"
backend = "stable_diffusion"
path = "models/vl.gguf"
capabilities = ["text_encoder"]

[[models]]
id = "qwen_edit"
backend = "stable_diffusion"
path = "models/qwen_edit.gguf"
vae_path = "models/qwen_vae.safetensors"
lora_dir = "models/loras"
encoder_model_id = "vl_enc"
architecture = "qwen_image_edit"
capabilities = ["image_generation", "image_editing"]
"#,
        );
        let mut gpu_hw = dummy_hardware();
        gpu_hw.gpus.push(crate::hardware::GpuDevice {
            index: 0,
            name: "Test GPU 6GB".to_string(),
            vendor: crate::hardware::GpuVendor::NvidiaCuda,
            vram_total_mib: 5816,
            vram_free_mib: 5000,
        });
        let sup = ModelSupervisor::load(root.path.clone(), &EngineConfig::default(), gpu_hw)
            .unwrap();
        let prompt = sup.build_internal_brain_prompt("primary");
        assert!(prompt.contains("[AIECO_INTERNAL_BRAIN]"));
        let scoped = sup.build_internal_brain_prompt_scoped("primary", Some(&[]));
        assert!(!scoped.contains("thinking(chat"));
        // Mini inject stays compact (only peer IDs + capabilities, no full param specs or LoRA dump)
        assert!(prompt.contains("Self: primary(chat|primary:"));
        assert!(prompt.contains("Primary: primary"));
        assert!(prompt.contains("thinking(chat,thinking)"));
        assert!(prompt.contains("qwen_edit(image_generation,image_editing)"));
        assert!(!prompt.contains("| params: prompt:string"));
        assert!(!prompt.contains("qwen-edit-skin"));
        assert!(prompt.contains(r#"{"inspect":["<id>"]}"#));
        assert!(prompt.contains("<aieco_recall>"));

        // On-demand inspect returns full params + usable/shared LoRAs for requested peer(s) only
        let inspect_reqs = parse_internal_delegations(
            r#"<aieco_delegate>{"inspect":["qwen_edit","thinking"]}</aieco_delegate>"#,
        )
        .unwrap();
        let targets = inspect_reqs[0].inspect_targets().unwrap();
        assert_eq!(targets, vec!["qwen_edit".to_string(), "thinking".to_string()]);
        let dossier = sup.inspect_peers_details("primary", &targets, None);
        assert!(dossier.contains("[AIECO_PEER_DETAILS"));
        assert!(dossier.contains("- qwen_edit [caps: image_generation, image_editing"));
        assert!(dossier.contains("qwen-edit-skin") && dossier.contains("Qwen-Edit-Relight"));
        assert!(dossier.contains("| params:"));

        let batch = parse_internal_delegations(
            r#"<aieco_delegate>[{"model":"thinking","prompt":"A","temperature":0.2},{"model":"qwen_edit","prompt":"B","loras":["qwen-edit-skin:1.0"]}]</aieco_delegate>"#,
        )
        .unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].temperature, Some(0.2));
        let parsed_loras = parse_lora_list_value(batch[1].loras.as_ref()).unwrap().unwrap();
        assert_eq!(parsed_loras, vec!["qwen-edit-skin:1".to_string()]);
        assert_eq!(sup.resolve_brain_target_id("thinking").as_deref(), Some("thinking"));

        let topo = sup.brain_topology_json();
        assert_eq!(topo["coupled_brain"], true);
        let topo_loras = topo["loras"].as_array().unwrap();
        assert_eq!(topo_loras.len(), 2);
        assert_eq!(topo_loras[0]["default_loaded"], false);
        assert_eq!(topo["models"].as_array().map(|a| a.len()), Some(4));

        let msgs = inject_internal_brain_system_prompt(
            vec![json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]})],
            &prompt,
        );
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(
            extract_latest_image_from_messages(&msgs),
            Some(("image/png", "QUJD"))
        );
    }

    #[test]
    fn intelligent_placement_uses_ram_slot_and_two_gpu_partitions() {
        let root = TempRoot::new("placement-planner");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.touch("models/thinking.gguf");
        root.touch("models/embed.gguf");
        root.write(
            "models/manifest.toml",
            r#"
[[models]]
id = "primary"
path = "models/primary.gguf"
capabilities = ["chat"]

[[models]]
id = "thinking"
path = "models/thinking.gguf"
capabilities = ["chat", "thinking"]

[[models]]
id = "embed"
path = "models/embed.gguf"
device = "cpu"
gpu_layers = 0
capabilities = ["embeddings"]
"#,
        );
        let mut gpu_hw = dummy_hardware();
        gpu_hw.gpus.push(crate::hardware::GpuDevice {
            index: 0,
            name: "Test GPU 6GB".to_string(),
            vendor: crate::hardware::GpuVendor::NvidiaCuda,
            vram_total_mib: 5816,
            vram_free_mib: 5000,
        });
        let sup = ModelSupervisor::load(root.path.clone(), &EngineConfig::default(), gpu_hw)
            .unwrap();
        let primary = sup.find_available_model("primary").unwrap().clone();
        let thinking = sup.find_available_model("thinking").unwrap().clone();
        let embed = sup.find_available_model("embed").unwrap().clone();

        // CPU/embeddings always use FastRamSlot.
        assert_eq!(
            sup.plan_model_placement_with_vram(&embed, Some(4000), false),
            PlacementTarget::FastRamSlot
        );
        // When gpu_proc is empty, primary uses PrimaryGpu.
        assert_eq!(
            sup.plan_model_placement_with_vram(&primary, Some(4000), false),
            PlacementTarget::PrimaryGpu
        );

        // Simulate primary occupying gpu_proc using a dummy sleeping child.
        let child = Command::new("sleep").arg("10").spawn().unwrap();
        *sup.gpu_proc.lock() = Some(ManagedChild {
            model_id: "primary".to_string(),
            port: 18081,
            child,
        });

        // With 2500 MiB free VRAM (1988 MiB after 512 MiB headroom), 2nd model gets SecondaryGpu.
        assert_eq!(
            sup.plan_model_placement_with_vram(&thinking, Some(2500), false),
            PlacementTarget::SecondaryGpu {
                partition_budget_mib: 1988
            }
        );
        // With only 1200 MiB free VRAM (688 MiB < 1024 MiB) or Gaming Mode, 2nd model offloads to FastRamSlot.
        assert_eq!(
            sup.plan_model_placement_with_vram(&thinking, Some(1200), false),
            PlacementTarget::FastRamSlot
        );
        assert_eq!(
            sup.plan_model_placement_with_vram(&thinking, Some(2500), true),
            PlacementTarget::FastRamSlot
        );

        sup.unload_gpu_model();
    }

    #[test]
    fn modular_brain_config_gates_individual_modules() {
        let root = TempRoot::new("modular-gating");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.touch("models/embed.gguf");
        root.write(
            "models/manifest.toml",
            r#"
[[models]]
id = "primary"
path = "models/primary.gguf"
capabilities = ["chat"]

[[models]]
id = "embed"
path = "models/embed.gguf"
device = "cpu"
gpu_layers = 0
capabilities = ["embeddings"]
"#,
        );
        let mut cfg = EngineConfig::default();
        cfg.brain.embeddings = false;
        let sup = ModelSupervisor::load(root.path.clone(), &cfg, dummy_hardware()).unwrap();
        assert!(sup.find_available_model("primary").is_some());
        assert!(sup.find_available_model("embed").is_none());

        cfg.brain.enabled = false;
        let sup_disabled = ModelSupervisor::load(root.path.clone(), &cfg, dummy_hardware()).unwrap();
        assert!(sup_disabled.find_available_model("primary").is_none());
        assert!(sup_disabled.find_available_model("embed").is_none());
        assert_eq!(sup_disabled.brain_topology_json()["brain_enabled"], false);
    }

    #[tokio::test]
    async fn external_provider_component_gates_placement_and_runs_through_brain() {
        use axum::{Json, Router, http::StatusCode, routing::post};
        use tokio::net::TcpListener;

        async fn mock_openai(Json(body): Json<Value>) -> (StatusCode, Json<Value>) {
            let prompt = body["messages"]
                .as_array()
                .and_then(|a| a.last())
                .and_then(|m| m["content"].as_str())
                .unwrap_or("");
            (
                StatusCode::OK,
                Json(json!({
                    "id": "ext-test-1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": format!("remote_reply:{prompt}")},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
                })),
            )
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let app = Router::new().route("/v1/chat/completions", post(mock_openai));
            let _ = axum::serve(listener, app).await;
        });

        let root = TempRoot::new("ext-brain-runtime");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.write(
            "models/manifest.toml",
            "[[models]]\nid = \"primary\"\npath = \"models/primary.gguf\"\ncapabilities = [\"chat\"]\n",
        );

        let mut cfg = EngineConfig::default();
        cfg.resolve_paths(&root.path);
        cfg.ensure_dirs().unwrap();
        let mut secrets = SecretStore::default();
        secrets.set("provider:nvidia", "nvapi-mock-token");
        secrets.save(&cfg.secrets_file).unwrap();

        cfg.models.insert(
            "nvidia_nemotron".to_string(),
            crate::config::ModelConfigOverride {
                enabled: Some(true),
                backend: Some("external".to_string()),
                provider: Some("nvidia".to_string()),
                remote_model: Some("nvidia/llama-3.1-nemotron-70b-instruct".to_string()),
                base_url: Some(format!("http://{addr}/v1")),
                secret_ref: Some("provider:nvidia".to_string()),
                purpose: Some("Cloud large reasoning".to_string()),
                capabilities: Some(vec!["chat".to_string()]),
                recommended_ctx: Some(32768),
                ..Default::default()
            },
        );

        let sup = ModelSupervisor::load(root.path.clone(), &cfg, dummy_hardware()).unwrap();
        let ext_model = sup.find_available_model("nvidia_nemotron").unwrap().clone();
        assert_eq!(
            sup.plan_model_placement_with_vram(&ext_model, None, false),
            PlacementTarget::ExternalRemote {
                provider: ExternalProviderKind::Nvidia
            }
        );

        // Catalog shown to internal brain models must include the external component.
        let brain_prompt = sup.build_internal_brain_prompt("primary");
        assert!(brain_prompt.contains("nvidia_nemotron"));
        assert!(brain_prompt.contains("external(nvidia)"));

        // Direct completion routes to the external HTTP endpoint without local GPU spawn.
        let resp = sup
            .openai_chat_completions(
                "nvidia_nemotron",
                json!({
                    "model": "nvidia_nemotron",
                    "messages": [{"role": "user", "content": "ping"}],
                    "internal_brain": false
                }),
            )
            .await
            .unwrap();
        match resp {
            OpenAiChatResponse::Json(body) => {
                assert_eq!(
                    body["choices"][0]["message"]["content"],
                    "remote_reply:ping"
                );
            }
            _ => panic!("expected Json response"),
        }

        // Flipping brain.external = false cleanly disables external components.
        let mut off_cfg = cfg.clone();
        off_cfg.brain.external = false;
        let off_path = root.path.join("config/off.json");
        off_cfg.save(&off_path).unwrap();
        sup.reload_brain_config(&off_path).unwrap();
        assert!(sup.find_available_model("nvidia_nemotron").is_none());
    }

    #[test]
    fn sd_image_gen_args_include_ref_init_and_sampling_options() {
        let refs = vec!["/tmp/ref0.png".to_string(), "/tmp/ref1.png".to_string()];
        let opts = ImageGenerationOptions {
            ref_images_base64: vec![],
            init_image_base64: None,
            strength: Some(0.65),
            steps: Some(24),
            cfg_scale: Some(2.5),
            guidance: Some(4.0),
            sampling_method: Some("dpm++2m".to_string()),
            scheduler: Some("karras".to_string()),
            vae_tiling: Some(true),
            seed: Some(12345),
            negative_prompt: Some("blurry".to_string()),
            mask_image_base64: None,
            control_image_base64: None,
            control_strength: Some(0.8),
            control_type: None,
            control_net_path: None,
            loras: None,
        };
        let args = build_sd_image_gen_args(
            "model.gguf",
            "enc.gguf",
            None,
            "vae.safetensors",
            None,
            None,
            None,
            Some("flux3"),
            Some("qwen3vl"),
            "make it rainy night",
            512,
            512,
            "4",
            false,
            &refs,
            Some("/tmp/init.png"),
            Some("/tmp/mask.png"),
            Some("/tmp/ctrl.png"),
            &opts,
            "/tmp/out.png",
        )
        .unwrap();
        let ref_flags: Vec<&str> = args
            .windows(2)
            .filter(|w| w[0] == "-r")
            .map(|w| w[1].as_str())
            .collect();
        assert_eq!(ref_flags, vec!["/tmp/ref0.png", "/tmp/ref1.png"]);
        let flag_val = |flag: &str| {
            let idx = args.iter().position(|a| a == flag).unwrap();
            args[idx + 1].as_str()
        };
        assert_eq!(flag_val("-i"), "/tmp/init.png");
        assert_eq!(flag_val("--strength"), "0.650");
        assert_eq!(flag_val("--steps"), "24");
        assert_eq!(flag_val("--cfg-scale"), "2.50");
        assert_eq!(flag_val("--guidance"), "4.00");
        assert_eq!(flag_val("--sampling-method"), "dpm++2m");
        assert_eq!(flag_val("--seed"), "12345");
        assert_eq!(flag_val("-n"), "blurry");
        assert_eq!(flag_val("--mask"), "/tmp/mask.png");
        assert_eq!(flag_val("--control-image"), "/tmp/ctrl.png");
        assert_eq!(flag_val("--control-strength"), "0.800");

        // 1. Default Qwen-Image-Edit without requested LoRAs loads ZERO LoRAs.
        let qwen_base_args = build_sd_image_gen_args(
            "qwen-image-edit-2511-Q4_K_M.gguf",
            "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            Some("Qwen2.5-VL-7B-Instruct-mmproj-F16.gguf"),
            "qwen_image_vae.safetensors",
            None,
            Some("models/utils/image_gen/loras"),
            None,
            Some("qwen_image_edit"),
            Some("qwen2vl"),
            "change dress to emerald green satin",
            512,
            768,
            "4",
            false,
            &refs[..1],
            None,
            None,
            None,
            &ImageGenerationOptions::default(),
            "/tmp/qwen_base_out.png",
        )
        .unwrap();
        let qwen_base_val = |flag: &str| {
            let idx = qwen_base_args.iter().position(|a| a == flag).unwrap();
            qwen_base_args[idx + 1].as_str()
        };
        assert_eq!(qwen_base_val("--llm"), "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf");
        assert_eq!(qwen_base_val("--llm_vision"), "Qwen2.5-VL-7B-Instruct-mmproj-F16.gguf");
        assert_eq!(qwen_base_val("--vae"), "qwen_image_vae.safetensors");
        assert_eq!(qwen_base_val("--model-args"), "qwen_image_zero_cond_t=true");
        assert_eq!(qwen_base_val("--flow-shift"), "3");
        assert_eq!(qwen_base_val("--cfg-scale"), "2.50");
        assert_eq!(qwen_base_val("--steps"), "16");
        assert_eq!(qwen_base_val("-r"), "/tmp/ref0.png");
        assert!(!qwen_base_args.iter().any(|a| a == "--lora-model-dir"));
        assert!(!qwen_base_val("--prompt").contains("<lora:"));

        // 2. Explicit on-demand LoRA selection loads only requested LoRAs and adapts defaults.
        let mut lora_opts = ImageGenerationOptions::default();
        lora_opts.loras = Some(vec![
            "qwen-edit-skin:1.0".to_string(),
            "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16:1.0".to_string(),
        ]);
        let qwen_args = build_sd_image_gen_args(
            "qwen-image-edit-2511-Q4_K_M.gguf",
            "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            Some("Qwen2.5-VL-7B-Instruct-mmproj-F16.gguf"),
            "qwen_image_vae.safetensors",
            None,
            Some("models/utils/image_gen/loras"),
            None,
            Some("qwen_image_edit"),
            Some("qwen2vl"),
            "enhance natural skin details",
            512,
            768,
            "4",
            false,
            &refs[..1],
            None,
            None,
            None,
            &lora_opts,
            "/tmp/qwen_out.png",
        )
        .unwrap();
        let qwen_val = |flag: &str| {
            let idx = qwen_args.iter().position(|a| a == flag).unwrap();
            qwen_args[idx + 1].as_str()
        };
        assert_eq!(qwen_val("--lora-model-dir"), "models/utils/image_gen/loras");
        assert_eq!(qwen_val("--cfg-scale"), "1.00");
        assert_eq!(qwen_val("--steps"), "8");
        assert!(qwen_val("--prompt").contains("<lora:qwen-edit-skin:1.0>"));
        assert!(qwen_val("--prompt").contains("<lora:Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16:1.0>"));

        let kontext_args = build_sd_image_gen_args(
            "flux1-kontext-dev-Q4_K_M.gguf",
            "t5xxl_fp16.safetensors",
            None,
            "ae.safetensors",
            Some("clip_l.safetensors"),
            None,
            None,
            Some("flux_kontext"),
            Some("t5xxl"),
            "change dress to emerald green satin",
            512,
            768,
            "4",
            false,
            &refs[..1],
            None,
            None,
            None,
            &ImageGenerationOptions::default(),
            "/tmp/kontext_out.png",
        )
        .unwrap();
        let kontext_val = |flag: &str| {
            let idx = kontext_args.iter().position(|a| a == flag).unwrap();
            kontext_args[idx + 1].as_str()
        };
        assert_eq!(kontext_val("--t5xxl"), "t5xxl_fp16.safetensors");
        assert_eq!(kontext_val("--clip_l"), "clip_l.safetensors");
        assert_eq!(kontext_val("--steps"), "20");
        assert_eq!(kontext_val("--cfg-scale"), "1.00");
        assert_eq!(kontext_val("--guidance"), "2.50");
        assert_eq!(kontext_val("-r"), "/tmp/ref0.png");
        assert!(!kontext_args.iter().any(|a| a == "--llm" || a == "-i" || a == "--model-args"));

        let chroma_args = build_sd_image_gen_args(
            "Chroma1-HD-Q5_K_M.gguf",
            "t5xxl_fp16.safetensors",
            None,
            "ae.safetensors",
            None,
            None,
            None,
            Some("chroma"),
            Some("t5xxl"),
            "cinematic portrait",
            768,
            768,
            "4",
            false,
            &refs[..1],
            None,
            None,
            None,
            &ImageGenerationOptions::default(),
            "/tmp/chroma_out.png",
        )
        .unwrap();
        let chroma_val = |flag: &str| {
            let idx = chroma_args.iter().position(|a| a == flag).unwrap();
            chroma_args[idx + 1].as_str()
        };
        assert_eq!(chroma_val("--t5xxl"), "t5xxl_fp16.safetensors");
        assert_eq!(chroma_val("--steps"), "24");
        assert_eq!(chroma_val("--cfg-scale"), "3.80");
        assert_eq!(chroma_val("--model-args"), "chroma_use_dit_mask=false");
        assert_eq!(chroma_val("-i"), "/tmp/ref0.png");
        assert!(!chroma_args.iter().any(|a| a == "--llm" || a == "--guidance"));
    }

    #[test]
    fn embedding_task_prefix_and_matryoshka_truncation_work() {
        let prepped = prepare_embedding_inputs(
            &["rust async".to_string(), "search_query: already prefixed".to_string()],
            Some("search_query"),
        )
        .unwrap();
        assert_eq!(prepped[0], "search_query: rust async");
        assert_eq!(prepped[1], "search_query: already prefixed");

        let truncated = truncate_and_normalize_embedding(vec![3.0, 4.0, 99.0], Some(2));
        assert_eq!(truncated.len(), 2);
        assert!((truncated[0] - 0.6).abs() < 1e-5);
        assert!((truncated[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn delegation_exchange_state_chains_text_and_images_across_models() {
        let mut ex = DelegationExchangeState::default();
        ex.last_text = Some("neon bridge in rain".to_string());
        assert_eq!(
            substitute_prev_placeholder("Generate: $prev", &ex),
            "Generate: neon bridge in rain"
        );
        assert_eq!(
            substitute_prev_placeholder("$prev", &ex),
            "neon bridge in rain"
        );

        ex.record_image(
            "qwen_image_edit",
            "generated_image",
            Some(PathBuf::from("data/generated/out.png")),
            "image/png",
            "QUJD".to_string(),
            true,
        );
        // Segmentation masks/instances stay in dedicated $mask/$instances RAM slots without clobbering $image.
        ex.record_mask_or_instances(
            "cpsam_segmentation",
            "segmentation_mask",
            None,
            "image/png",
            "TVNL".to_string(),
            false,
        );
        assert_eq!(ex.last_image_base64.as_deref(), Some("QUJD"));
        assert_eq!(ex.last_mask_base64.as_deref(), Some("TVNL"));
        assert_eq!(
            substitute_prev_placeholder("$image", &ex),
            "data/generated/out.png"
        );
        assert_eq!(
            substitute_prev_placeholder("$mask", &ex),
            "ram://segmentation_mask"
        );
        assert_eq!(ex.hop_images_for_caller.len(), 2);
        assert_eq!(ex.artifacts.len(), 2);
        assert_eq!(ex.artifacts[0].model, "qwen_image_edit");

        let emb_summary = summarize_embeddings_for_brain(&json!({
            "model": "nomic_embed",
            "dimensions": 2,
            "task_type": "search_query",
            "embeddings": [[1.0, 0.0], [0.0, 1.0]]
        }));
        let parsed: Value = serde_json::from_str(&emb_summary).unwrap();
        assert_eq!(parsed["count"], 2);
        assert_eq!(parsed["pairwise_cosine"][0]["cosine"], 0.0);
    }

    #[tokio::test]
    async fn soul_injection_self_state_and_memory_reflection_work() {
        use axum::{Json, Router, http::StatusCode, routing::post};
        use std::sync::{Arc as StdArc, Mutex as StdMutex};
        use tokio::net::TcpListener;

        let seen_system = StdArc::new(StdMutex::new(Vec::<String>::new()));
        let seen_ref = StdArc::clone(&seen_system);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let app = Router::new().route(
                "/v1/chat/completions",
                post(move |Json(body): Json<Value>| {
                    let seen = StdArc::clone(&seen_ref);
                    async move {
                        let sys = body["messages"]
                            .as_array()
                            .and_then(|arr| arr.first())
                            .and_then(|m| m["content"].as_str())
                            .unwrap_or("")
                            .to_string();
                        seen.lock().unwrap().push(sys);
                        (
                            StatusCode::OK,
                            Json(json!({
                                "id": "soul-test-1",
                                "object": "chat.completion",
                                "created": 0,
                                "model": body["model"],
                                "choices": [{
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": "Understood.\n<aieco_memory>{\"kind\":\"preference\",\"note\":\"Keep architecture grounded in Rust\"}</aieco_memory>"
                                    },
                                    "finish_reason": "stop"
                                }],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}
                            })),
                        )
                    }
                }),
            );
            let _ = axum::serve(listener, app).await;
        });

        let root = TempRoot::new("soul-runtime");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.write(
            "models/manifest.toml",
            "[[models]]\nid = \"primary\"\npath = \"models/primary.gguf\"\ncapabilities = [\"chat\"]\n",
        );
        root.write(
            "config/SOUL.md",
            "# Test Soul\n\nI am the unified voice of TestAIEco.",
        );

        let mut cfg = EngineConfig::default();
        cfg.resolve_paths(&root.path);
        cfg.ensure_dirs().unwrap();
        let mut secrets = SecretStore::default();
        secrets.set("provider:openai", "sk-mock-soul");
        secrets.save(&cfg.secrets_file).unwrap();
        cfg.models.insert(
            "soul_peer".to_string(),
            crate::config::ModelConfigOverride {
                enabled: Some(true),
                backend: Some("external".to_string()),
                provider: Some("openai".to_string()),
                remote_model: Some("gpt-4o-mini".to_string()),
                base_url: Some(format!("http://{addr}/v1")),
                secret_ref: Some("provider:openai".to_string()),
                purpose: Some("Unified voice peer".to_string()),
                capabilities: Some(vec!["chat".to_string()]),
                ..Default::default()
            },
        );

        let sup = ModelSupervisor::load(root.path.clone(), &cfg, dummy_hardware()).unwrap();
        assert!(sup.soul_enabled());

        let resp = sup
            .openai_chat_completions(
                "soul_peer",
                json!({
                    "model": "soul_peer",
                    "messages": [{"role": "user", "content": "Who are you?"}],
                    "internal_brain": false
                }),
            )
            .await
            .unwrap();
        match resp {
            OpenAiChatResponse::Json(body) => {
                assert_eq!(body["choices"][0]["message"]["content"], "Understood.");
                assert_eq!(
                    body["aieco_soul_memories_added"][0]["note"],
                    "Keep architecture grounded in Rust"
                );
            }
            _ => panic!("expected Json"),
        }

        // Second turn should now include the stored episodic memory inside [AIECO_EPISODIC_MEMORY].
        let _ = sup
            .openai_chat_completions(
                "soul_peer",
                json!({
                    "model": "soul_peer",
                    "messages": [{"role": "user", "content": "Recall preference"}],
                    "internal_brain": false
                }),
            )
            .await
            .unwrap();

        let captured = seen_system.lock().unwrap();
        assert_eq!(captured.len(), 2);
        assert!(captured[0].contains("[AIECO_SOUL]"));
        assert!(captured[0].contains("unified voice of TestAIEco"));
        assert!(captured[0].contains("[AIECO_SELF_STATE]"));
        assert!(captured[0].contains("Active Voice: soul_peer"));
        assert!(captured[1].contains("Memories: 1 stored"));
        assert!(!captured[1].contains("Keep architecture grounded in Rust"));
        let recalled = sup.recall_knowledge("soul_peer", &["Rust architecture".to_string()], None);
        assert!(recalled.contains("Keep architecture grounded in Rust"));
    }

    #[tokio::test]
    async fn log_system_unloads_when_disabled_and_traces_multi_model_hops() {
        use axum::{Json, Router, http::StatusCode, routing::post};
        use tokio::net::TcpListener;

        let root = TempRoot::new("log-flow-runtime");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.write(
            "models/manifest.toml",
            "[[models]]\nid = \"primary\"\npath = \"models/primary.gguf\"\ncapabilities = [\"chat\"]\n",
        );

        // 1. Disabled at load: logger stays None (not loaded) and creates no log files.
        let mut cfg_off = EngineConfig::default();
        cfg_off.log.enabled = false;
        cfg_off.resolve_paths(&root.path);
        cfg_off.ensure_dirs().unwrap();
        assert!(!cfg_off.log.dir.exists());

        let sup_off = ModelSupervisor::load(root.path.clone(), &cfg_off, dummy_hardware()).unwrap();
        assert!(!sup_off.is_log_loaded());
        assert!(!cfg_off.log.log_file_path().exists());

        // 2. Enabled with multi-model internal delegation: trace request -> model_a -> model_b -> model_a -> response.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let app = Router::new().route(
                "/v1/chat/completions",
                post(|Json(body): Json<Value>| async move {
                    let model = body["model"].as_str().unwrap_or("");
                    let last = body["messages"]
                        .as_array()
                        .and_then(|arr| arr.last())
                        .and_then(|m| m["content"].as_str())
                        .unwrap_or("");
                    let reply = if model == "coordinator_ext" && !last.contains("AIECO_DELEGATION_RESULT") {
                        "<aieco_delegate>{\"model\":\"worker_ext\",\"prompt\":\"Analyze design\"}</aieco_delegate>".to_string()
                    } else if model == "worker_ext" {
                        "Detailed peer analysis".to_string()
                    } else {
                        "Final synthesized answer".to_string()
                    };
                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "log-hop-1",
                            "object": "chat.completion",
                            "created": 0,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": reply},
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22}
                        })),
                    )
                }),
            );
            let _ = axum::serve(listener, app).await;
        });

        let mut cfg_on = EngineConfig::default();
        cfg_on.log.enabled = true;
        cfg_on.log.level = LogLevel::Info;
        cfg_on.log.console = false;
        cfg_on.resolve_paths(&root.path);
        cfg_on.ensure_dirs().unwrap();

        let mut secrets = SecretStore::default();
        secrets.set("provider:openai", "sk-mock-log-secret-token");
        secrets.save(&cfg_on.secrets_file).unwrap();
        for id in ["coordinator_ext", "worker_ext"] {
            cfg_on.models.insert(
                id.to_string(),
                crate::config::ModelConfigOverride {
                    enabled: Some(true),
                    backend: Some("external".to_string()),
                    provider: Some("openai".to_string()),
                    remote_model: Some(id.to_string()),
                    base_url: Some(format!("http://{addr}/v1")),
                    secret_ref: Some("provider:openai".to_string()),
                    capabilities: Some(vec!["chat".to_string()]),
                    ..Default::default()
                },
            );
        }

        let sup_on = ModelSupervisor::load(root.path.clone(), &cfg_on, dummy_hardware()).unwrap();
        assert!(sup_on.is_log_loaded());

        let resp = sup_on
            .openai_chat_completions(
                "coordinator_ext",
                json!({
                    "_aieco_source": "API /v1/chat/completions",
                    "model": "coordinator_ext",
                    "messages": [{"role": "user", "content": "Coordinate with worker"}],
                    "allowed_models": ["worker_ext"],
                    "soul": false
                }),
            )
            .await
            .unwrap();
        match resp {
            OpenAiChatResponse::Json(body) => {
                assert_eq!(body["choices"][0]["message"]["content"], "Final synthesized answer");
            }
            _ => panic!("expected Json"),
        }

        let snap = sup_on.log_snapshot_json(50).unwrap();
        let joined = snap["lines"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("REQ#0001 request -> coordinator_ext"));
        assert!(joined.contains("coordinator_ext -> worker_ext (pass:"));
        assert!(joined.contains("worker_ext -> coordinator_ext (return:"));
        assert!(joined.contains("DONE request -> coordinator_ext -> worker_ext -> coordinator_ext -> response"));

        // Toggling log.enabled = false unloads logger cleanly.
        let mut disabled_log = cfg_on.log.clone();
        disabled_log.enabled = false;
        sup_on.apply_log_config(&disabled_log).unwrap();
        assert!(!sup_on.is_log_loaded());
    }

    #[test]
    fn ram_only_media_storage_avoids_disk_writes_by_default() {
        let root = TempRoot::new("ram-media-storage");
        root.touch("models/primary.gguf");
        root.write(
            "models/manifest.toml",
            "[[models]]\nid = \"primary\"\npath = \"models/primary.gguf\"\ncapabilities = [\"chat\"]\n",
        );
        let mut cfg = EngineConfig::default();
        assert!(!cfg.storage.save_media_to_disk);
        cfg.resolve_paths(&root.path);

        let sup = ModelSupervisor::load(root.path.clone(), &cfg, dummy_hardware()).unwrap();
        assert!(!sup.save_media_to_disk());
        let gen_dir = sup.media_output_dir("generated");
        assert!(!gen_dir.starts_with(&root.path));

        let mut exchange = DelegationExchangeState::default();
        let summary_json = sup
            .summarize_segmentation_for_brain(
                "cpsam_segmentation",
                &json!({
                    "instance_count": 1,
                    "mask_png_base64": base64::engine::general_purpose::STANDARD.encode(b"FAKEPNG"),
                }),
                &mut exchange,
            )
            .unwrap();
        let parsed: Value = serde_json::from_str(&summary_json).unwrap();
        assert_eq!(parsed["stored_in"], "ram");
        assert!(parsed.get("mask_path").is_none());
        assert!(!root.path.join("data/generated").exists());
        assert_eq!(exchange.artifacts[0].path, "ram://cpsam_segmentation/segmentation_mask");

        // Enabling storage.save_media_to_disk switches media output back to data/.
        let mut disk_cfg = cfg.clone();
        disk_cfg.storage.save_media_to_disk = true;
        let cfg_path = root.path.join("config/config.json");
        disk_cfg.save(&cfg_path).unwrap();
        sup.reload_brain_config(&cfg_path).unwrap();
        assert!(sup.save_media_to_disk());
        assert_eq!(sup.media_output_dir("generated"), sup.data_dir.join("generated"));
    }

    #[test]
    fn shared_lora_pool_checks_architecture_and_filters_compatible_models() {
        let root = TempRoot::new("shared-lora-compat");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("runtimes/stable-diffusion.cpp/sd-cli");
        root.touch("models/primary.gguf");
        root.touch("models/enc.gguf");
        root.touch("models/vae.safetensors");
        root.touch("models/qwen1.gguf");
        root.touch("models/qwen2.gguf");
        root.touch("models/flux1.gguf");
        root.write(
            "models/manifest.toml",
            r#"
[[models]]
id = "primary"
path = "models/primary.gguf"
capabilities = ["chat"]

[[models]]
id = "enc"
backend = "stable_diffusion"
path = "models/enc.gguf"
capabilities = ["text_encoder"]

[[models]]
id = "qwen_img_a"
backend = "stable_diffusion"
architecture = "qwen_image_edit"
path = "models/qwen1.gguf"
vae_path = "models/vae.safetensors"
encoder_model_id = "enc"
lora_dir = "models/utils/image_gen/loras"
capabilities = ["image_generation"]

[[models]]
id = "qwen_img_b"
backend = "stable_diffusion"
architecture = "qwen_image"
path = "models/qwen2.gguf"
vae_path = "models/vae.safetensors"
encoder_model_id = "enc"
capabilities = ["image_generation"]

[[models]]
id = "flux_other"
backend = "stable_diffusion"
architecture = "flux"
path = "models/flux1.gguf"
vae_path = "models/vae.safetensors"
clip_l_path = "models/vae.safetensors"
encoder_model_id = "enc"
capabilities = ["image_generation"]
"#,
        );
        std::fs::create_dir_all(root.path.join("models/utils/image_gen/loras")).unwrap();

        let write_dummy_safetensors = |rel: &str, key: &str| {
            let hdr = serde_json::json!({
                key: {"dtype": "BF16", "shape": [8, 8], "data_offsets": [0, 8]}
            })
            .to_string();
            let mut blob = (hdr.len() as u64).to_le_bytes().to_vec();
            blob.extend_from_slice(hdr.as_bytes());
            blob.extend_from_slice(&[0u8; 8]);
            std::fs::write(root.path.join(rel), blob).unwrap();
        };

        write_dummy_safetensors(
            "models/utils/image_gen/loras/qwen_shared.safetensors",
            "diffusion_model.transformer_blocks.0.attn.add_k_proj.lora_A.weight",
        );
        write_dummy_safetensors(
            "models/utils/image_gen/loras/flux_only.safetensors",
            "lora_unet_double_blocks_0_img_attn.lora_down.weight",
        );

        let mut cfg = EngineConfig::default();
        cfg.resolve_paths(&root.path);
        let sup = ModelSupervisor::load(root.path.clone(), &cfg, dummy_hardware()).unwrap();

        let qwen_a = sup.find_available_runtime_model("qwen_img_a").unwrap();
        let flux_m = sup.find_available_runtime_model("flux_other").unwrap();
        let qwen_path = root
            .path
            .join("models/utils/image_gen/loras/qwen_shared.safetensors");
        let flux_path = root
            .path
            .join("models/utils/image_gen/loras/flux_only.safetensors");

        sup.verify_lora_compatible_for_model(&qwen_a, "qwen_shared", Some(&qwen_path))
            .unwrap();
        assert!(
            sup.verify_lora_compatible_for_model(&qwen_a, "flux_only", Some(&flux_path))
                .is_err()
        );
        sup.verify_lora_compatible_for_model(&flux_m, "flux_only", Some(&flux_path))
            .unwrap();

        let loras_json = sup.all_available_loras_json();
        let arr = loras_json.as_array().unwrap();
        let qwen_entry = arr.iter().find(|r| r["name"] == "qwen_shared").unwrap();
        assert_eq!(qwen_entry["shared"], true);
        let compat_models: Vec<&str> = qwen_entry["compatible_models"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(compat_models.contains(&"qwen_img_a"));
        assert!(compat_models.contains(&"qwen_img_b"));
        assert!(!compat_models.contains(&"flux_other"));
    }

    #[test]
    fn dynamic_model_gets_full_brain_symmetry_and_shared_loras_after_reload() {
        let root = TempRoot::new("dyn-model-brain-symmetry");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("runtimes/stable-diffusion.cpp/sd-cli");
        root.touch("models/primary.gguf");
        root.touch("models/dyn_chat.gguf");
        root.touch("models/enc.gguf");
        root.touch("models/vae.safetensors");
        root.touch("models/dyn_qwen.gguf");
        root.write(
            "models/manifest.toml",
            r#"
[[models]]
id = "primary"
path = "models/primary.gguf"
purpose = "Main coordinator"
capabilities = ["chat"]

[[models]]
id = "enc"
backend = "stable_diffusion"
path = "models/enc.gguf"
capabilities = ["text_encoder"]
"#,
        );
        std::fs::create_dir_all(root.path.join("models/utils/image_gen/loras")).unwrap();
        let qwen_hdr = serde_json::json!({
            "diffusion_model.transformer_blocks.0.attn.add_k_proj.lora_A.weight": {"dtype": "BF16", "shape": [8, 8], "data_offsets": [0, 8]}
        })
        .to_string();
        let mut blob = (qwen_hdr.len() as u64).to_le_bytes().to_vec();
        blob.extend_from_slice(qwen_hdr.as_bytes());
        blob.extend_from_slice(&[0u8; 8]);
        std::fs::write(
            root.path
                .join("models/utils/image_gen/loras/skin_dyn.safetensors"),
            blob,
        )
        .unwrap();

        let cfg_path = root.path.join("config/config.json");
        let mut cfg = EngineConfig::default();
        cfg.resolve_paths(&root.path);
        cfg.save(&cfg_path).unwrap();

        let sup = ModelSupervisor::load(root.path.clone(), &cfg, dummy_hardware()).unwrap();
        sup.set_config_path(&cfg_path);

        // Now dynamically add a chat model AND an image model with explicit architecture -> reload live
        let mut cfg2 = EngineConfig::load_existing_or_default(&cfg_path).unwrap();
        cfg2.models.insert(
            "dyn_fast".to_string(),
            crate::config::ModelConfigOverride {
                enabled: Some(true),
                backend: Some("llama".to_string()),
                path: Some("models/dyn_chat.gguf".to_string()),
                purpose: Some("Ultra-fast dynamic assistant".to_string()),
                capabilities: Some(vec!["chat".to_string(), "thinking".to_string()]),
                ..Default::default()
            },
        );
        cfg2.models.insert(
            "dyn_img".to_string(),
            crate::config::ModelConfigOverride {
                enabled: Some(true),
                backend: Some("stable_diffusion".to_string()),
                architecture: Some("qwen_image_edit".to_string()),
                path: Some("models/dyn_qwen.gguf".to_string()),
                vae_path: Some("models/vae.safetensors".to_string()),
                encoder_model_id: Some("enc".to_string()),
                purpose: Some("Dynamically pulled image editor".to_string()),
                capabilities: Some(vec!["image_generation".to_string()]),
                ..Default::default()
            },
        );
        cfg2.save(&cfg_path).unwrap();
        sup.reload_brain_config(&cfg_path).unwrap();

        // 1. Primary immediately sees BOTH new dynamic models (compact peers)
        let primary_mini = sup.build_internal_brain_prompt("primary");
        assert!(primary_mini.contains("dyn_fast(chat,thinking)"));
        assert!(primary_mini.contains("dyn_img(image_generation)"));

        // 2. Dynamic chat model ITSELF gets full symmetrical Brain mini inject knowing primary & dyn_img
        let dyn_mini = sup.build_internal_brain_prompt("dyn_fast");
        assert!(dyn_mini.contains("Self: dyn_fast(chat,thinking:Ultra-fast dynamic assistant) | Primary: primary"));
        assert!(dyn_mini.contains("primary(chat)"));
        assert!(dyn_mini.contains("dyn_img(image_generation)"));

        // 3. Inspecting ['dyn_img'] or recalling 'skin_dyn' returns full params + shared 'skin_dyn' LoRA
        let details = sup.inspect_peers_details("dyn_fast", &["dyn_img".to_string()], None);
        assert!(details.contains("skin_dyn [shared arch=qwen_image_edit/qwen_image]"));
        assert!(details.contains("loras?:"));
        let recall = sup.recall_knowledge("dyn_fast", &["skin_dyn".to_string()], None);
        assert!(recall.contains("skin_dyn"));
    }

    #[tokio::test]
    async fn internal_brain_works_alongside_external_tools_and_delegates() {
        use axum::{Json, Router, http::StatusCode, routing::post};
        use tokio::net::TcpListener;

        let root = TempRoot::new("tools-with-brain");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.touch("models/peer.gguf");

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured_systems = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let calls = Arc::new(AtomicUsize::new(0));
        let cap_clone = Arc::clone(&captured_systems);
        let calls_clone = Arc::clone(&calls);

        tokio::spawn(async move {
            let app = Router::new().route(
                "/v1/chat/completions",
                post(move |Json(payload): Json<Value>| {
                    let cap = Arc::clone(&cap_clone);
                    let cnt = Arc::clone(&calls_clone);
                    async move {
                        let sys = payload["messages"]
                            .as_array()
                            .and_then(|arr| {
                                arr.iter().find(|m| m["role"] == "system")
                            })
                            .and_then(|m| m["content"].as_str())
                            .unwrap_or("")
                            .to_string();
                        cap.lock().unwrap().push(sys);
                        let step = cnt.fetch_add(1, Ordering::SeqCst);
                        let body = if step == 0 {
                            json!({
                                "choices": [{
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "content": "<aieco_delegate>{\"model\":\"peer_b\",\"prompt\":\"check peer\"}</aieco_delegate>"
                                    }
                                }],
                                "usage": {"completion_tokens": 12}
                            })
                        } else if step == 1 {
                            json!({
                                "choices": [{
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "content": "peer_b alive"
                                    }
                                }],
                                "usage": {"completion_tokens": 4}
                            })
                        } else {
                            json!({
                                "choices": [{
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "role": "assistant",
                                        "content": "",
                                        "tool_calls": [{
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {"name": "list_tools", "arguments": "{}"}
                                        }]
                                    }
                                }],
                                "usage": {"completion_tokens": 8}
                            })
                        };
                        (StatusCode::OK, Json(body))
                    }
                }),
            );
            let _ = axum::serve(listener, app).await;
        });

        root.write(
            "models/manifest.toml",
            "[[models]]\nid = \"unused_local\"\npath = \"models/primary.gguf\"\ncapabilities = [\"chat\"]\n",
        );
        let mut cfg = EngineConfig::default();
        cfg.resolve_paths(&root.path);
        cfg.ensure_dirs().unwrap();
        let mut secrets = SecretStore::default();
        secrets.set("provider:openai", "sk-mock-tools-brain");
        secrets.save(&cfg.secrets_file).unwrap();
        cfg.brain.soul = true;
        cfg.brain.internal_brain = true;
        for (mid, caps) in [
            ("primary", vec!["chat".to_string()]),
            ("peer_b", vec!["chat".to_string(), "thinking".to_string()]),
        ] {
            cfg.models.insert(
                mid.to_string(),
                crate::config::ModelConfigOverride {
                    enabled: Some(true),
                    backend: Some("external".to_string()),
                    provider: Some("openai".to_string()),
                    remote_model: Some("gpt-4o-mini".to_string()),
                    base_url: Some(format!("http://{addr}/v1")),
                    secret_ref: Some("provider:openai".to_string()),
                    capabilities: Some(caps),
                    ..Default::default()
                },
            );
        }
        let sup = ModelSupervisor::load(root.path.clone(), &cfg, dummy_hardware()).unwrap();
        sup.activate_request_primary("primary");

        let resp = sup
            .openai_chat_completions(
                "primary",
                json!({
                    "model": "primary",
                    "messages": [{"role": "user", "content": "check your internal model calling system"}],
                    "tools": [{"type": "function", "function": {"name": "list_tools", "parameters": {}}}]
                }),
            )
            .await
            .unwrap();

        match resp {
            OpenAiChatResponse::Json(body) => {
                assert_eq!(body["aieco_delegation_chain"], json!(["peer_b"]));
                assert_eq!(
                    body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
                    "list_tools"
                );
            }
            _ => panic!("expected Json response"),
        }
        let captured = captured_systems.lock().unwrap();
        assert!(captured[0].contains("[AIECO_SOUL]"));
        assert!(captured[0].contains("[AIECO_INTERNAL_BRAIN]"));
        assert!(captured[0].contains("peer_b(chat,thinking|external(openai))"));
    }

    #[test]
    fn parse_internal_delegations_extracts_multiple_separate_tags() {
        let content = r#"
Here are the peers:
<aieco_delegate>{"model":"qwen3_vl_8b_thinking","prompt":"test 1"}</aieco_delegate>
<aieco_delegate>{"model":"qwen3_14b_heavy","prompt":"test 2"}</aieco_delegate>
"#;
        let reqs = parse_internal_delegations(content).unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].model, "qwen3_vl_8b_thinking");
        assert_eq!(reqs[1].model, "qwen3_14b_heavy");
    }

    #[test]
    fn split_think_and_output_extracts_reasoning_and_tags() {
        let (think, out) = split_think_and_output(
            "<think>\nstep 1\nstep 2\n</think>\n\nFinal **answer**.",
            Some("extra reasoning"),
        );
        assert!(think.contains("extra reasoning"));
        assert!(think.contains("step 1"));
        assert_eq!(out, "Final **answer**.");
    }

    #[test]
    fn sse_think_splitter_handles_split_tags_across_chunks() {
        let mut sp = SseThinkTagSplitter::default();
        let (t1, o1) = sp.push("Hello <thi");
        assert_eq!(t1, "");
        assert_eq!(o1, "Hello ");
        let (t2, o2) = sp.push("nk>deep thought</thi");
        assert_eq!(t2, "deep thought");
        assert_eq!(o2, "");
        let (t3, o3) = sp.push("nk>World");
        assert_eq!(t3, "");
        assert_eq!(o3, "World");
    }
}
