use serde::Serialize;

/// Ephemeral live-only event emitted over `/v1/debug/stream` (never stored on disk or retained as past history).
#[derive(Debug, Clone, Serialize)]
pub struct LiveDebugEvent {
    pub ts: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub detail: String,
}
