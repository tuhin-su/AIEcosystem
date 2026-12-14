use anyhow::{Context, Result, bail};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelConfigOverride {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vae_path: Option<String>,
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
    pub recommended_ctx: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_layers: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_in_ram: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache_type: Option<String>,
}

/// Portable model profile JSON format used by `export-model` and `import-model`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelProfile {
    pub schema_version: u32,
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vae_path: Option<String>,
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
            path: String::new(),
            mmproj_path: None,
            vae_path: None,
            encoder_model_id: None,
            prompt_model_id: None,
            purpose: None,
            size_mib: None,
            mmproj_size_mib: None,
            tier: Some("on_demand".to_string()),
            capabilities: Some(vec!["chat".to_string()]),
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
            path: Some(profile.path.clone()),
            mmproj_path: profile.mmproj_path.clone(),
            vae_path: profile.vae_path.clone(),
            encoder_model_id: profile.encoder_model_id.clone(),
            prompt_model_id: profile.prompt_model_id.clone(),
            purpose: profile.purpose.clone(),
            size_mib: profile.size_mib,
            mmproj_size_mib: profile.mmproj_size_mib,
            tier: profile.tier.clone(),
            capabilities: profile.capabilities.clone(),
            recommended_ctx: profile.recommended_ctx,
            gpu_layers: profile.gpu_layers,
            kv_in_ram: profile.kv_in_ram,
            kv_cache_type: profile.kv_cache_type.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct McpConfig {
    pub enabled: bool,
    pub http_bind: String,
    pub token_file: PathBuf,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            http_bind: "127.0.0.1:7878".to_string(),
            token_file: PathBuf::from("data/mcp-token"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    pub mcp: McpConfig,
    pub data_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub hardware_profile_path: PathBuf,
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
    pub models: BTreeMap<String, ModelConfigOverride>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            mcp: McpConfig::default(),
            data_dir: PathBuf::from("data"),
            manifest_path: PathBuf::from("models/manifest.toml"),
            hardware_profile_path: PathBuf::from("config/hardware_profile.toml"),
            single_model_mode: false,
            primary_model: None,
            always_load_when_idle: None,
            idle_unload_secs: None,
            disable_thinking: None,
            concise_responses: None,
            disabled_models: Vec::new(),
            enabled_models: None,
            models: BTreeMap::new(),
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
        // Older releases kept MCP settings under `communicator`. Ignore unrelated agent,
        // plugins, skills, memory, and UI settings during the migration.
        if value.get("mcp").is_none()
            && let Some(old) = value.get("communicator")
        {
            let mut cfg = Self::default();
            if let Some(bind) = old.get("http_bind").and_then(|v| v.as_str()) {
                cfg.mcp.http_bind = bind.to_string();
            }
            return Ok(cfg);
        }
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
        self.mcp.token_file = resolve_under(home, &self.mcp.token_file);
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        fs::create_dir_all(&self.data_dir)?;
        if let Some(parent) = self.mcp.token_file.parent() {
            fs::create_dir_all(parent)?;
        }
        if let Some(parent) = self.hardware_profile_path.parent() {
            fs::create_dir_all(parent)?;
        }
        Ok(())
    }

    pub fn load_or_create_mcp_token(&self) -> Result<String> {
        if let Ok(token) = std::env::var("AIECO_MCP_TOKEN") {
            if token.trim().len() < 32 {
                bail!("AIECO_MCP_TOKEN must contain at least 32 characters");
            }
            return Ok(token.trim().to_string());
        }
        if self.mcp.token_file.exists() {
            let token = fs::read_to_string(&self.mcp.token_file)
                .with_context(|| format!("Failed to read {}", self.mcp.token_file.display()))?;
            if token.trim().len() < 32 {
                bail!("MCP token file is invalid: expected at least 32 characters");
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&self.mcp.token_file, fs::Permissions::from_mode(0o600))?;
            }
            return Ok(token.trim().to_string());
        }

        let mut bytes = [0_u8; 32];
        rand::thread_rng().fill_bytes(&mut bytes);
        let token = bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        fs::write(&self.mcp.token_file, format!("{token}\n"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&self.mcp.token_file, fs::Permissions::from_mode(0o600))?;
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

pub fn resolve_engine_home(explicit: Option<&Path>) -> PathBuf {
    let env_home = std::env::var("AIECO_HOME").ok();
    let cwd = std::env::current_dir().ok();
    let user_home = std::env::var("HOME").ok().map(PathBuf::from);
    if let Some(path) = explicit {
        return path.to_path_buf();
    }
    if let Some(path) = env_home.filter(|path| !path.trim().is_empty()) {
        return PathBuf::from(path);
    }
    if let Some(path) = cwd
        .as_ref()
        .filter(|path| path.join("models/manifest.toml").is_file())
    {
        return path.to_path_buf();
    }
    let installed = PathBuf::from("/opt/aiecosystem");
    if installed.join("models/manifest.toml").is_file() {
        return installed;
    }
    if let Some(path) = user_home
        .map(|path| path.join(".local/share/aiecosystem"))
        .filter(|path| path.join("models/manifest.toml").is_file())
    {
        return path;
    }
    let compiled = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if compiled.join("models/manifest.toml").is_file() {
        return compiled;
    }
    cwd.unwrap_or(compiled)
}
