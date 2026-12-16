use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    /// Persist generated, upscaled, and segmentation images to `data/` on NVMe/disk.
    /// Default is `false` so runtime media stays in RAM / tmpfs with zero NVMe writes.
    pub save_media_to_disk: bool,
    /// Optional RAM-backed scratch directory for external tools (`sd-cli`) when
    /// `save_media_to_disk` is `false`. Defaults to `/dev/shm/aiecosystem` on Linux.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_scratch_dir: Option<PathBuf>,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            save_media_to_disk: false,
            ram_scratch_dir: None,
        }
    }
}
