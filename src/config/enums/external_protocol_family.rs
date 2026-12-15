use serde::{Deserialize, Serialize};

/// Wire API protocol spoken by an external model provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalProtocolFamily {
    /// OpenAI-compatible `/chat/completions`, `/embeddings`, and `/models` endpoints.
    OpenAiCompat,
    /// Anthropic Messages API (`/v1/messages`).
    Anthropic,
    /// Google Gemini Developer API (`v1beta/models/*:generateContent`).
    GoogleGemini,
}
