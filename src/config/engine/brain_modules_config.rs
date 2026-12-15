use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BrainModulesConfig {
    pub enabled: bool,
    pub soul: bool,
    pub internal_brain: bool,
    pub external: bool,
    pub chat: bool,
    pub vision: bool,
    pub ocr: bool,
    pub embeddings: bool,
    pub image_generation: bool,
    pub upscale: bool,
    pub segmentation: bool,
    pub visual_features: bool,
}

impl Default for BrainModulesConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            soul: true,
            internal_brain: true,
            external: true,
            chat: true,
            vision: true,
            ocr: true,
            embeddings: true,
            image_generation: true,
            upscale: true,
            segmentation: true,
            visual_features: true,
        }
    }
}
