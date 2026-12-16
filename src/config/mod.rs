mod engine;
mod enums;
mod external;
mod models;

pub use engine::{ApiConfig, BrainModulesConfig, EngineConfig, LogConfig, LogLevel, StorageConfig};
pub use enums::{ExternalProtocolFamily, ExternalProviderKind};
pub use external::{ExternalProviderConfig, SecretStore};
pub use models::{ModelConfigOverride, ModelProfile, RegisteredLora};

use std::path::{Path, PathBuf};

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
