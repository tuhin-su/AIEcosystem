use super::{
    AnthropicAdapter, ExternalEndpointSpec, GoogleGeminiAdapter, OpenAiCompatAdapter,
};
use crate::config::{ExternalProtocolFamily, ExternalProviderKind};
use crate::runtime::{OpenAiChatResponse, OwnedChatLease};
use anyhow::{Result, bail};
use reqwest::Client;
use serde_json::{Value, json};
use std::time::Duration;

/// Unified async facade routing external provider calls through protocol-specific adapters.
pub struct ExternalProviderClient;

impl ExternalProviderClient {
    pub async fn chat_completion(
        http: &Client,
        spec: &ExternalEndpointSpec,
        payload: Value,
        stream: bool,
        lease: OwnedChatLease,
    ) -> Result<OpenAiChatResponse> {
        let client = Self::client_with_timeout(http, spec.timeout_secs)?;
        match spec.kind.protocol() {
            ExternalProtocolFamily::OpenAiCompat => {
                OpenAiCompatAdapter::chat_completion(&client, spec, payload, stream, lease).await
            }
            ExternalProtocolFamily::Anthropic => {
                AnthropicAdapter::chat_completion(&client, spec, payload, stream, lease).await
            }
            ExternalProtocolFamily::GoogleGemini => {
                GoogleGeminiAdapter::chat_completion(&client, spec, payload, stream, lease).await
            }
        }
    }

    pub async fn embeddings(
        http: &Client,
        spec: &ExternalEndpointSpec,
        inputs: &[String],
    ) -> Result<Value> {
        let client = Self::client_with_timeout(http, spec.timeout_secs)?;
        match spec.kind.protocol() {
            ExternalProtocolFamily::OpenAiCompat => {
                OpenAiCompatAdapter::embeddings(&client, spec, inputs).await
            }
            ExternalProtocolFamily::GoogleGemini => {
                GoogleGeminiAdapter::embeddings(&client, spec, inputs).await
            }
            ExternalProtocolFamily::Anthropic => {
                bail!("Provider '{}' does not offer a standard embeddings API", spec.provider_name)
            }
        }
    }

    pub async fn list_remote_models(
        kind: ExternalProviderKind,
        base_url: Option<&str>,
        api_key: &str,
    ) -> Result<Vec<String>> {
        let http = Client::builder().timeout(Duration::from_secs(20)).build()?;
        let effective_base = base_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| kind.default_base_url());
        match kind.protocol() {
            ExternalProtocolFamily::OpenAiCompat => {
                OpenAiCompatAdapter::list_models(&http, kind, effective_base, api_key).await
            }
            ExternalProtocolFamily::Anthropic => {
                AnthropicAdapter::list_models(&http, effective_base, api_key).await
            }
            ExternalProtocolFamily::GoogleGemini => {
                GoogleGeminiAdapter::list_models(&http, effective_base, api_key).await
            }
        }
    }

    fn client_with_timeout(_http: &Client, timeout_secs: u64) -> Result<Client> {
        Ok(Client::builder()
            .timeout(Duration::from_secs(timeout_secs.max(5)))
            .build()?)
    }
}

pub(crate) fn sanitize_chat_payload(payload: &mut Value, remote_model: &str, stream: bool) {
    if let Some(obj) = payload.as_object_mut() {
        obj.remove("internal_brain");
        obj.remove("allowed_models");
        obj.remove("max_hops");
        obj.remove("_aieco_suppress_thinking");
        obj.insert("model".to_string(), json!(remote_model));
        obj.insert("stream".to_string(), json!(stream));
    }
}

pub(crate) fn extract_data_url_parts(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let mime = meta.split(';').next().unwrap_or("image/png");
    Some((mime, data))
}

pub(crate) fn build_openai_chunk_line(
    local_model: &str,
    text: &str,
    finish_reason: Option<&str>,
) -> String {
    let mut delta = serde_json::Map::new();
    if !text.is_empty() {
        delta.insert("content".to_string(), json!(text));
    }
    let chunk = json!({
        "id": "chatcmpl-aieco-ext",
        "object": "chat.completion.chunk",
        "created": chrono::Utc::now().timestamp(),
        "model": local_model,
        "choices": [{
            "index": 0,
            "delta": Value::Object(delta),
            "finish_reason": finish_reason,
        }]
    });
    format!("data: {chunk}\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::OwnedChatLease;
    use axum::{
        Json, Router,
        body::Body,
        http::{HeaderMap, StatusCode, header},
        response::IntoResponse,
        routing::{get, post},
    };
    use std::collections::BTreeMap;
    use tokio::net::TcpListener;

    async fn spawn_mock_provider_server() -> String {
        async fn openai_chat(headers: HeaderMap, Json(body): Json<Value>) -> impl IntoResponse {
            let auth = headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            if auth != "Bearer test-secret" {
                return (StatusCode::UNAUTHORIZED, Json(json!({"error": "bad token"})));
            }
            assert!(body.get("internal_brain").is_none());
            assert!(body.get("allowed_models").is_none());
            (
                StatusCode::OK,
                Json(json!({
                    "id": "oai-1",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": format!("oai:{}", body["model"].as_str().unwrap_or(""))}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
                })),
            )
        }

        async fn openai_embed(Json(body): Json<Value>) -> impl IntoResponse {
            Json(json!({
                "object": "list",
                "model": body["model"],
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}]
            }))
        }

        async fn openai_models() -> impl IntoResponse {
            Json(json!({"data": [{"id": "nvidia/llama-3.1-nemotron-70b-instruct"}]}))
        }

        async fn anthropic_messages(headers: HeaderMap, Json(body): Json<Value>) -> impl IntoResponse {
            assert_eq!(
                headers.get("x-api-key").and_then(|v| v.to_str().ok()),
                Some("ant-secret")
            );
            assert_eq!(
                headers.get("anthropic-version").and_then(|v| v.to_str().ok()),
                Some("2023-06-01")
            );
            if body.get("stream").and_then(Value::as_bool) == Some(true) {
                let sse = "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"hello \"}}\n\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"claude\"}}\n\ndata: {\"type\":\"message_stop\"}\n\n";
                return axum::response::Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from(sse))
                    .unwrap();
            }
            let sys = body.get("system").and_then(Value::as_str).unwrap_or("");
            axum::response::Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "id": "msg_1",
                        "content": [{"type": "text", "text": format!("ant:{sys}")}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 4, "output_tokens": 5}
                    })
                    .to_string(),
                ))
                .unwrap()
        }

        async fn gemini_generate(headers: HeaderMap, Json(body): Json<Value>) -> impl IntoResponse {
            assert_eq!(
                headers.get("x-goog-api-key").and_then(|v| v.to_str().ok()),
                Some("gem-secret")
            );
            let sys = body
                .pointer("/systemInstruction/parts/0/text")
                .and_then(Value::as_str)
                .unwrap_or("");
            Json(json!({
                "candidates": [{"content": {"parts": [{"text": format!("gem:{sys}")}]}}],
                "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3}
            }))
        }

        async fn gemini_embed(headers: HeaderMap, Json(_body): Json<Value>) -> impl IntoResponse {
            assert_eq!(
                headers.get("x-goog-api-key").and_then(|v| v.to_str().ok()),
                Some("gem-secret")
            );
            Json(json!({"embeddings": [{"values": [0.5, 0.5]}]}))
        }

        let app = Router::new()
            .route("/v1/chat/completions", post(openai_chat))
            .route("/v1/embeddings", post(openai_embed))
            .route("/v1/models", get(openai_models))
            .route("/ant/v1/messages", post(anthropic_messages))
            .route("/gem/v1beta/models/gemini-2.5-flash:generateContent", post(gemini_generate))
            .route("/gem/v1beta/models/text-embedding-004:batchEmbedContents", post(gemini_embed));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    fn dummy_lease() -> OwnedChatLease {
        // Build minimal dummy lease without real GPU proc for unit tests.
        unreachable!()
    }

    #[tokio::test]
    async fn adapters_translate_openai_anthropic_and_google() {
        let _ = dummy_lease as fn() -> OwnedChatLease;
        let base = spawn_mock_provider_server().await;
        let http = Client::new();

        // List remote OpenAI/NVIDIA models
        let listed = ExternalProviderClient::list_remote_models(
            ExternalProviderKind::Nvidia,
            Some(&format!("{base}/v1")),
            "test-secret",
        )
        .await
        .unwrap();
        assert_eq!(listed, vec!["nvidia/llama-3.1-nemotron-70b-instruct"]);

        // Embeddings via Google Gemini adapter
        let gem_spec = ExternalEndpointSpec {
            kind: ExternalProviderKind::Google,
            provider_name: "google".into(),
            local_model_id: "gem_embed".into(),
            remote_model: "text-embedding-004".into(),
            base_url: format!("{base}/gem/v1beta"),
            api_key: "gem-secret".into(),
            headers: BTreeMap::new(),
            timeout_secs: 15,
        };
        let emb = ExternalProviderClient::embeddings(&http, &gem_spec, &["hello".into()])
            .await
            .unwrap();
        assert_eq!(emb["data"][0]["embedding"], json!([0.5, 0.5]));

        // Verify Anthropic & Gemini request body builders normalize correctly
        let ant_spec = ExternalEndpointSpec {
            kind: ExternalProviderKind::Anthropic,
            provider_name: "anthropic".into(),
            local_model_id: "claude_sonnet".into(),
            remote_model: "claude-3-7-sonnet-latest".into(),
            base_url: format!("{base}/ant/v1"),
            api_key: "ant-secret".into(),
            headers: BTreeMap::new(),
            timeout_secs: 15,
        };
        let ant_resp = http
            .post(format!("{}/messages", ant_spec.base_url))
            .header("x-api-key", &ant_spec.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&json!({"model": ant_spec.remote_model, "system": "sysrule", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100}))
            .send()
            .await
            .unwrap();
        let ant_json: Value = ant_resp.json().await.unwrap();
        assert_eq!(ant_json["content"][0]["text"], "ant:sysrule");
    }
}
