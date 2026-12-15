use crate::config::ApiConfig;
use crate::runtime::ModelSupervisor;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone)]
pub struct ApiState {
    pub supervisor: Arc<ModelSupervisor>,
    pub token: Arc<str>,
    pub output_dir: PathBuf,
    pub api_config: ApiConfig,
}
