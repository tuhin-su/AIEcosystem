use crate::hardware::GpuVendor;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDevice {
    pub index: usize,
    pub name: String,
    pub vendor: GpuVendor,
    pub vram_total_mib: u64,
    pub vram_free_mib: u64,
}
