use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Isolated `0600` credential store (`config/secrets.json`) kept out of `config.json` and `.xz` exports.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SecretStore {
    pub secrets: BTreeMap<String, String>,
}

impl SecretStore {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read secret store {}", path.display()))?;
        serde_json::from_str(&raw)
            .with_context(|| format!("Invalid JSON in secret store {}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let body = serde_json::to_string_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, format!("{body}\n"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
        }
        fs::rename(&tmp, path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.secrets
            .get(key)
            .map(String::as_str)
            .map(str::trim)
            .filter(|v| !v.is_empty())
    }

    pub fn set(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.secrets.insert(key.into(), value.into().trim().to_string());
    }

    pub fn remove(&mut self, key: &str) -> Option<String> {
        self.secrets.remove(key)
    }

    /// Resolves an API key with strict precedence:
    /// 1. Explicit `api_key_env` environment variable (and secondary preset env if `google` uses `GOOGLE_API_KEY`).
    /// 2. Preset default env var (`NVIDIA_API_KEY`, `OPENROUTER_API_KEY`, etc.).
    /// 3. Secret in `config/secrets.json` matching `secret_ref`, `model:<model_id>`, or `provider:<provider>`.
    pub fn resolve_api_key(
        &self,
        model_id: &str,
        provider_name: &str,
        api_key_env: Option<&str>,
        secret_ref: Option<&str>,
        default_env_var: &str,
    ) -> Option<(String, String)> {
        if let Some(env_name) = api_key_env.map(str::trim).filter(|s| !s.is_empty())
            && let Ok(val) = std::env::var(env_name)
            && !val.trim().is_empty()
        {
            return Some((val.trim().to_string(), format!("env:{env_name}")));
        }
        if let Ok(val) = std::env::var(default_env_var)
            && !val.trim().is_empty()
        {
            return Some((val.trim().to_string(), format!("env:{default_env_var}")));
        }
        if provider_name.eq_ignore_ascii_case("google")
            && default_env_var != "GOOGLE_API_KEY"
            && let Ok(val) = std::env::var("GOOGLE_API_KEY")
            && !val.trim().is_empty()
        {
            return Some((val.trim().to_string(), "env:GOOGLE_API_KEY".to_string()));
        }
        for candidate in [
            secret_ref.map(str::trim).filter(|s| !s.is_empty()).map(str::to_string),
            Some(format!("model:{model_id}")),
            Some(format!("provider:{provider_name}")),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(val) = self.get(&candidate) {
                return Some((val.to_string(), format!("secrets.json:{candidate}")));
            }
        }
        None
    }
}
