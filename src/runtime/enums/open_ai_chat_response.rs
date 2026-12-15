use crate::runtime::OwnedChatLease;
use axum::body::Bytes;
use serde_json::Value;
use tokio::sync::mpsc;

pub enum OpenAiChatResponse {
    Json(Value),
    Stream {
        response: reqwest::Response,
        lease: OwnedChatLease,
    },
    SseChannel {
        rx: mpsc::Receiver<std::result::Result<Bytes, std::io::Error>>,
        lease: OwnedChatLease,
    },
    UpstreamError {
        status: u16,
        body: Value,
    },
}
