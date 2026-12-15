use super::{ExternalEndpointSpec, build_openai_chunk_line, extract_data_url_parts};
use crate::runtime::{OpenAiChatResponse, OwnedChatLease};
use anyhow::{Context, Result, bail};
use axum::body::Bytes;
use reqwest::Client;
use serde_json::{Value, json};
use tokio::sync::mpsc;

const ANTHROPIC_VERSION: &str = "2023-06-01";

/// HTTP adapter translating OpenAI chat payloads to and from Anthropic's `/v1/messages` API.
pub struct AnthropicAdapter;

impl AnthropicAdapter {
    fn build_request_body(spec: &ExternalEndpointSpec, payload: &Value, stream: bool) -> Value {
        let mut system_parts = Vec::new();
        let mut out_messages = Vec::new();
        if let Some(messages) = payload.get("messages").and_then(Value::as_array) {
            for msg in messages {
                let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
                if role == "system" {
                    if let Some(text) = msg.get("content").and_then(Value::as_str)
                        && !text.trim().is_empty()
                    {
                        system_parts.push(text.to_string());
                    }
                    continue;
                }
                let mapped_role = if role == "assistant" { "assistant" } else { "user" };
                let mapped_content = match msg.get("content") {
                    Some(Value::String(s)) => json!(s),
                    Some(Value::Array(parts)) => {
                        let mut blocks = Vec::new();
                        for part in parts {
                            if let Some(url) =
                                part.pointer("/image_url/url").and_then(Value::as_str)
                                && let Some((mime, b64)) = extract_data_url_parts(url)
                            {
                                blocks.push(json!({
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": mime,
                                        "data": b64,
                                    }
                                }));
                            } else if let Some(text) = part.get("text").and_then(Value::as_str) {
                                blocks.push(json!({"type": "text", "text": text}));
                            }
                        }
                        Value::Array(blocks)
                    }
                    _ => json!(""),
                };
                out_messages.push(json!({
                    "role": mapped_role,
                    "content": mapped_content,
                }));
            }
        }

        let max_tokens = payload
            .get("max_tokens")
            .or_else(|| payload.get("max_completion_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(4096)
            .max(1);

        let mut req = json!({
            "model": spec.remote_model,
            "max_tokens": max_tokens,
            "messages": out_messages,
            "stream": stream,
        });
        if !system_parts.is_empty() {
            req["system"] = json!(system_parts.join("\n\n"));
        }
        if let Some(temp) = payload.get("temperature").and_then(Value::as_f64) {
            req["temperature"] = json!(temp);
        }
        if let Some(top_p) = payload.get("top_p").and_then(Value::as_f64) {
            req["top_p"] = json!(top_p);
        }
        if let Some(top_k) = payload.get("top_k").and_then(Value::as_u64) {
            req["top_k"] = json!(top_k);
        }
        if let Some(stop) = payload.get("stop") {
            if let Some(s) = stop.as_str() {
                req["stop_sequences"] = json!([s]);
            } else if stop.is_array() {
                req["stop_sequences"] = stop.clone();
            }
        }
        req
    }

    pub async fn chat_completion(
        http: &Client,
        spec: &ExternalEndpointSpec,
        payload: Value,
        stream: bool,
        lease: OwnedChatLease,
    ) -> Result<OpenAiChatResponse> {
        let url = format!("{}/messages", spec.base_url.trim_end_matches('/'));
        let body = Self::build_request_body(spec, &payload, stream);
        let mut req = http
            .post(&url)
            .header("x-api-key", &spec.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .json(&body);
        for (k, v) in &spec.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let mut resp = req
            .send()
            .await
            .with_context(|| format!("Failed to reach Anthropic at {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let raw = resp.text().await.unwrap_or_default();
            let parsed = serde_json::from_str::<Value>(&raw).unwrap_or_else(|_| json!({"error": raw}));
            return Ok(OpenAiChatResponse::UpstreamError { status, body: parsed });
        }

        if stream {
            let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(32);
            let local_model = spec.local_model_id.clone();
            tokio::spawn(async move {
                let mut buffer = String::new();
                while let Ok(Some(chunk)) = resp.chunk().await {
                    buffer.push_str(&String::from_utf8_lossy(&chunk));
                    while let Some(pos) = buffer.find('\n') {
                        let line = buffer[..pos].trim_end_matches('\r').to_string();
                        buffer.drain(..=pos);
                        if let Some(data) = line.strip_prefix("data: ")
                            && let Ok(ev) = serde_json::from_str::<Value>(data)
                        {
                            let ev_type = ev.get("type").and_then(Value::as_str).unwrap_or("");
                            if ev_type == "content_block_delta"
                                && let Some(text) = ev.pointer("/delta/text").and_then(Value::as_str)
                            {
                                let sse = build_openai_chunk_line(&local_model, text, None);
                                if tx.send(Ok(Bytes::from(sse))).await.is_err() {
                                    return;
                                }
                            } else if ev_type == "message_stop" {
                                let sse = build_openai_chunk_line(&local_model, "", Some("stop"));
                                let _ = tx.send(Ok(Bytes::from(sse))).await;
                                let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                                return;
                            }
                        }
                    }
                }
                let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
            });
            return Ok(OpenAiChatResponse::SseChannel { rx, lease });
        }

        let raw: Value = resp.json().await.context("Invalid JSON from Anthropic")?;
        let text = raw
            .get("content")
            .and_then(Value::as_array)
            .map(|blocks| {
                blocks
                    .iter()
                    .filter_map(|b| {
                        (b.get("type").and_then(Value::as_str) == Some("text"))
                            .then(|| b.get("text").and_then(Value::as_str))
                            .flatten()
                    })
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();
        let input_tokens = raw.pointer("/usage/input_tokens").and_then(Value::as_u64).unwrap_or(0);
        let output_tokens = raw.pointer("/usage/output_tokens").and_then(Value::as_u64).unwrap_or(0);

        Ok(OpenAiChatResponse::Json(json!({
            "id": raw.get("id").and_then(Value::as_str).unwrap_or("msg-aieco"),
            "object": "chat.completion",
            "created": chrono::Utc::now().timestamp(),
            "model": spec.local_model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": raw.get("stop_reason").and_then(Value::as_str).unwrap_or("stop"),
            }],
            "usage": {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }
        })))
    }

    pub async fn list_models(http: &Client, base_url: &str, api_key: &str) -> Result<Vec<String>> {
        let url = format!("{}/models", base_url.trim_end_matches('/'));
        let resp = http
            .get(&url)
            .header("x-api-key", api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .send()
            .await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("Failed to list Anthropic models ({status}): {text}");
        }
        let body: Value = resp.json().await?;
        let mut ids: Vec<String> = body
            .get("data")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        ids.sort();
        ids.dedup();
        Ok(ids)
    }
}
