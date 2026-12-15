use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct EngineRuntimeStatus {
    pub active_gpu_model: Option<String>,
    pub active_secondary_gpu_model: Option<String>,
    pub active_ram_model: Option<String>,
    pub always_load_when_idle: bool,
    pub idle_unload_secs: u64,
    pub idle_for_secs: Option<u64>,
    pub gaming_mode: bool,
    pub gaming_reason: Option<String>,
    pub on_ac_power: bool,
    pub warnings: Vec<String>,
}
