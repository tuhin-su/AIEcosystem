use crate::config::ExternalProviderKind;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Named external provider profile reusable across multiple registered models.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ExternalProviderConfig {
    pub kind: ExternalProviderKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secret_ref: Option<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
}

impl Default for ExternalProviderConfig {
    fn default() -> Self {
        Self {
            kind: ExternalProviderKind::OpenAi,
            base_url: None,
            api_key_env: None,
            secret_ref: None,
            headers: BTreeMap::new(),
            timeout_secs: Some(120),
        }
    }
}
