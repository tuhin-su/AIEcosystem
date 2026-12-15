use crate::config::ExternalProviderKind;
use std::collections::BTreeMap;

/// Resolved endpoint metadata and credentials required to invoke an external provider model.
#[derive(Debug, Clone)]
pub struct ExternalEndpointSpec {
    pub kind: ExternalProviderKind,
    pub provider_name: String,
    pub local_model_id: String,
    pub remote_model: String,
    pub base_url: String,
    pub api_key: String,
    pub headers: BTreeMap<String, String>,
    pub timeout_secs: u64,
}
