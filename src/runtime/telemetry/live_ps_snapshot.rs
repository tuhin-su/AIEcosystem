use super::LiveProcessEntry;
use crate::hardware::LiveGpuTelemetry;
use serde::Serialize;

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
