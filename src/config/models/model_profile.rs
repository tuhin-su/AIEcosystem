use super::ModelConfigOverride;
use serde::{Deserialize, Serialize};

/// Portable model profile JSON format used by `export-model` and `import-model`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelProfile {
    pub schema_version: u32,
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secret_ref: Option<String>,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vae_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_l_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_loras: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder_model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub purpose: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_mib: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_size_mib: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recommended_ctx: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_layers: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_in_ram: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub set_as_primary: Option<bool>,
}

impl Default for ModelProfile {
    fn default() -> Self {
        Self {
            schema_version: 1,
            id: String::new(),
            backend: Some("llama".to_string()),
            provider: None,
            remote_model: None,
            base_url: None,
            api_key_env: None,
            secret_ref: None,
            path: String::new(),
            mmproj_path: None,
            vae_path: None,
            clip_l_path: None,
            lora_dir: None,
            default_loras: None,
            encoder_model_id: None,
            prompt_model_id: None,
            purpose: None,
            size_mib: None,
            mmproj_size_mib: None,
            tier: Some("on_demand".to_string()),
            capabilities: Some(vec!["chat".to_string()]),
            architecture: None,
            recommended_ctx: None,
            gpu_layers: None,
            kv_in_ram: None,
            kv_cache_type: None,
            set_as_primary: None,
        }
    }
}

impl From<&ModelProfile> for ModelConfigOverride {
    fn from(profile: &ModelProfile) -> Self {
        Self {
            enabled: Some(true),
            backend: profile.backend.clone(),
            provider: profile.provider.clone(),
            remote_model: profile.remote_model.clone(),
            base_url: profile.base_url.clone(),
            api_key_env: profile.api_key_env.clone(),
            secret_ref: profile.secret_ref.clone(),
            path: Some(profile.path.clone()),
            mmproj_path: profile.mmproj_path.clone(),
            vae_path: profile.vae_path.clone(),
            clip_l_path: profile.clip_l_path.clone(),
            lora_dir: profile.lora_dir.clone(),
            default_loras: profile.default_loras.clone(),
            encoder_model_id: profile.encoder_model_id.clone(),
            prompt_model_id: profile.prompt_model_id.clone(),
            purpose: profile.purpose.clone(),
            size_mib: profile.size_mib,
            mmproj_size_mib: profile.mmproj_size_mib,
            tier: profile.tier.clone(),
            capabilities: profile.capabilities.clone(),
            architecture: profile.architecture.clone(),
            recommended_ctx: profile.recommended_ctx,
            gpu_layers: profile.gpu_layers,
            kv_in_ram: profile.kv_in_ram,
            kv_cache_type: profile.kv_cache_type.clone(),
        }
    }
}
