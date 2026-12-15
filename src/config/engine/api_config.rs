use serde::{Deserialize, Serialize};
use std::path::PathBuf;

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ApiConfig {
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub openai_enabled: bool,
    #[serde(default = "default_true")]
    pub ollama_enabled: bool,
    pub http_bind: String,
    pub token_file: PathBuf,
}

impl Default for ApiConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            openai_enabled: true,
            ollama_enabled: true,
            http_bind: "127.0.0.1:7878".to_string(),
            token_file: PathBuf::from("data/api-token"),
        }
    }
}
