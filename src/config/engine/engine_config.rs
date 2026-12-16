use super::{ApiConfig, BrainModulesConfig, LogConfig, StorageConfig};
use crate::config::{ExternalProviderConfig, ModelConfigOverride, RegisteredLora};
use anyhow::{Context, Result, bail};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    pub brain: BrainModulesConfig,
    pub api: ApiConfig,
    pub log: LogConfig,
    pub storage: StorageConfig,
    pub data_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub hardware_profile_path: PathBuf,
    pub secrets_file: PathBuf,
    pub soul_path: PathBuf,
    pub single_model_mode: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primary_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub always_load_when_idle: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idle_unload_secs: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub concise_responses: Option<bool>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub disabled_models: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled_models: Option<Vec<String>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub external_providers: BTreeMap<String, ExternalProviderConfig>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<String, ModelConfigOverride>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub loras: BTreeMap<String, RegisteredLora>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            brain: BrainModulesConfig::default(),
            api: ApiConfig::default(),
            log: LogConfig::default(),
            storage: StorageConfig::default(),
            data_dir: PathBuf::from("data"),
            manifest_path: PathBuf::from("models/manifest.toml"),
            hardware_profile_path: PathBuf::from("config/hardware_profile.toml"),
            secrets_file: PathBuf::from("config/secrets.json"),
            soul_path: PathBuf::from("config/SOUL.md"),
            single_model_mode: false,
            primary_model: None,
            always_load_when_idle: None,
            idle_unload_secs: None,
            disable_thinking: None,
            concise_responses: None,
            disabled_models: Vec::new(),
            enabled_models: None,
            external_providers: BTreeMap::new(),
            models: BTreeMap::new(),
            loras: BTreeMap::new(),
        }
    }
}

impl EngineConfig {
    pub fn load_existing_or_default(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read config at {}", path.display()))?;
        let value: serde_json::Value = serde_json::from_str(&raw)
            .with_context(|| format!("Invalid JSON in {}", path.display()))?;
        serde_json::from_value(value)
            .with_context(|| format!("Invalid engine config in {}", path.display()))
    }

    pub fn load_or_init(path: &Path) -> Result<Self> {
        if path.exists() {
            return Self::load_existing_or_default(path);
        }

        let config = Self::default();
        config.save(path)?;
        Ok(config)
    }

    /// Persist configuration atomically while keeping relative paths clean when possible.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let body = serde_json::to_string_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, format!("{body}\n"))?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn resolve_paths(&mut self, home: &Path) {
        self.data_dir = resolve_under(home, &self.data_dir);
        self.manifest_path = resolve_under(home, &self.manifest_path);
        self.hardware_profile_path = resolve_under(home, &self.hardware_profile_path);
        self.secrets_file = resolve_under(home, &self.secrets_file);
        self.soul_path = resolve_under(home, &self.soul_path);
        self.log.dir = resolve_under(home, &self.log.dir);
        self.api.token_file = resolve_under(home, &self.api.token_file);
        if let Some(ref mut scratch) = self.storage.ram_scratch_dir {
            *scratch = resolve_under(home, scratch);
        }
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        fs::create_dir_all(&self.data_dir)?;
        if let Some(parent) = self.api.token_file.parent() {
            fs::create_dir_all(parent)?;
        }
        if let Some(parent) = self.hardware_profile_path.parent() {
            fs::create_dir_all(parent)?;
        }
        if let Some(parent) = self.secrets_file.parent() {
            fs::create_dir_all(parent)?;
        }
        if self.log.enabled {
            fs::create_dir_all(&self.log.dir)?;
        }
        Ok(())
    }

    pub fn load_or_create_api_token(&self) -> Result<String> {
        if let Ok(token) = std::env::var("AIECO_API_TOKEN") {
            if token.trim().len() < 32 {
                bail!("AIECO_API_TOKEN must contain at least 32 characters");
            }
            return Ok(token.trim().to_string());
        }
        if self.api.token_file.exists() {
            let token = fs::read_to_string(&self.api.token_file)
                .with_context(|| format!("Failed to read {}", self.api.token_file.display()))?;
            if token.trim().len() < 32 {
                bail!("API token file is invalid: expected at least 32 characters");
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&self.api.token_file, fs::Permissions::from_mode(0o600))?;
            }
            return Ok(token.trim().to_string());
        }

        let mut bytes = [0_u8; 32];
        rand::thread_rng().fill_bytes(&mut bytes);
        let token = bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        fs::write(&self.api.token_file, format!("{token}\n"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&self.api.token_file, fs::Permissions::from_mode(0o600))?;
        }
        Ok(token)
    }
}

fn resolve_under(home: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        home.join(path)
    }
}
