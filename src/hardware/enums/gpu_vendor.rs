use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    NvidiaCuda,
    AmdRocm,
    AppleMetal,
    VulkanGeneric,
    CpuOnly,
}
