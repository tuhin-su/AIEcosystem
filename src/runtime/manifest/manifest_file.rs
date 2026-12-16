use super::ManifestModel;
use serde::Deserialize;

pub const DEFAULT_IDLE_UNLOAD_SECS: u64 = 180;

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
    pub llama_cli: Option<String>,
    pub llama_mtmd_cli: Option<String>,
    pub llama_ocr2_dir: Option<String>,
    pub llama_ocr2_server: Option<String>,
    pub stable_diffusion_cli: Option<String>,
    pub onnxruntime_lib: Option<String>,
}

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
