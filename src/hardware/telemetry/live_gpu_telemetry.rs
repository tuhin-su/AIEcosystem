use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct LiveGpuTelemetry {
    pub index: usize,
    pub name: String,
    pub vram_used_mib: u64,
    pub vram_total_mib: u64,
    pub gpu_util_pct: Option<u32>,
    pub temp_c: Option<u32>,
}
