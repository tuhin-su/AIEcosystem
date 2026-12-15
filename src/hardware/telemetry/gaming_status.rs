use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct GamingStatus {
    pub active: bool,
    pub reason: Option<String>,
    #[allow(dead_code)]
    pub external_vram_mib: u64,
    pub free_vram_mib: u64,
    pub on_ac_power: bool,
}
