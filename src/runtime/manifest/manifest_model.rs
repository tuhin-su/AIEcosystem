use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestModel {
    pub id: String,
    #[serde(default = "enabled_by_default")]
    pub enabled: bool,
    pub backend: Option<String>,
    pub provider: Option<String>,
    pub remote_model: Option<String>,
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    pub secret_ref: Option<String>,
    #[serde(default)]
    pub path: String,
    pub mmproj_path: Option<String>,
    pub vae_path: Option<String>,
    pub clip_l_path: Option<String>,
    pub lora_dir: Option<String>,
    pub default_loras: Option<Vec<String>>,
    pub encoder_model_id: Option<String>,
    pub prompt_model_id: Option<String>,
    pub purpose: Option<String>,
    #[serde(default)]
    pub size_mib: f64,
    pub mmproj_size_mib: Option<f64>,
    #[serde(default = "default_tier")]
    pub tier: String,
    #[allow(dead_code)]
    pub capabilities: Option<Vec<String>>,
    pub architecture: Option<String>,
    pub device: Option<String>,
    pub context_limit: Option<u32>,
    pub recommended_ctx: Option<u32>,
    pub estimated_vram_mib: Option<u64>,
    pub estimated_ram_mib: Option<u64>,
    pub gpu_layers: Option<i32>,
    pub kv_in_ram: Option<bool>,
    pub kv_cache_type: Option<String>,
    pub flash_attn: Option<bool>,
    pub runner: Option<String>,
    pub launch_args: Option<Vec<String>>,
    pub long_ctx_args: Option<Vec<String>>,
    pub missing_components: Option<Vec<String>>,
}

fn enabled_by_default() -> bool {
    true
}

pub fn default_tier() -> String {
    "on_demand".to_string()
}

impl ManifestModel {
    pub fn supports(&self, capability: &str) -> bool {
        self.capabilities
            .as_ref()
            .is_some_and(|capabilities| capabilities.iter().any(|item| item == capability))
    }

    pub fn is_external(&self) -> bool {
        self.backend.as_deref() == Some("external")
    }

    pub fn is_helper_encoder(&self) -> bool {
        self.supports("text_encoder")
            && self.capabilities.as_deref().is_some_and(|caps| caps.len() == 1)
    }

    pub fn is_thinking_model(&self) -> bool {
        self.supports("thinking")
            || self.supports("deep_reasoning")
            || self.supports("heavy_reasoning")
    }
}
