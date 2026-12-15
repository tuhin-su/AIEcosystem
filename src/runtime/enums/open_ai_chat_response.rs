use crate::runtime::OwnedChatLease;
use serde_json::Value;

pub enum OpenAiChatResponse {
    Json(Value),
    Stream {
        response: reqwest::Response,
        lease: OwnedChatLease,
    },
    UpstreamError {
        status: u16,
        body: Value,
    },
}
