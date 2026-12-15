use super::ApiState;
use crate::communicator::build_router;
use anyhow::Result;
use tokio::net::TcpListener;

/// Modular HTTP API server class wrapping `ApiState` and Axum router lifecycle.
pub struct ApiServer {
    pub state: ApiState,
}

impl ApiServer {
    pub fn new(state: ApiState) -> Self {
        Self { state }
    }

    pub async fn start(self, bind_addr: &str) -> Result<()> {
        let listener = TcpListener::bind(bind_addr).await?;
        tracing::info!(
            "AIEcosystem API listening on http://{bind_addr} (openai={}, ollama={})",
            self.state.api_config.openai_enabled,
            self.state.api_config.ollama_enabled
        );
        axum::serve(listener, build_router(self.state)).await?;
        Ok(())
    }
}
