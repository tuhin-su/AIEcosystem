use super::{ExternalEndpointSpec, build_openai_chunk_line, extract_data_url_parts};
use crate::runtime::{OpenAiChatResponse, OwnedChatLease};
use anyhow::{Context, Result, bail};
use axum::body::Bytes;
use reqwest::Client;
use serde_json::{Value, json};
use tokio::sync::mpsc;

/// HTTP adapter translating OpenAI requests to Google Gemini's `v1beta` REST API using `x-goog-api-key`.
pub struct GoogleGeminiAdapter;

impl GoogleGeminiAdapter {
    fn build_request_body(payload: &Value) -> Value {
        let mut system_parts = Vec::new();
        let mut contents = Vec::new();

        if let Some(messages) = payload.get("messages").and_then(Value::as_array) {
            for msg in messages {
                let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
                if role == "system" {
                    if let Some(text) = msg.get("content").and_then(Value::as_str)
                        && !text.trim().is_empty()
                    {
                        system_parts.push(json!({"text": text}));
                    }
                    continue;
                }
                let gemini_role = if role == "assistant" { "model" } else { "user" };
                let parts = match msg.get("content") {
                    Some(Value::String(s)) => vec![json!({"text": s})],
                    Some(Value::Array(arr)) => {
                        let mut out = Vec::new();
                        for part in arr {
                            if let Some(url) =
                                part.pointer("/image_url/url").and_then(Value::as_str)
                                && let Some((mime, b64)) = extract_data_url_parts(url)
                            {
                                out.push(json!({
                                    "inlineData": {
                                        "mimeType": mime,
                                        "data": b64,
                                    }
                                }));
                            } else if let Some(text) = part.get("text").and_then(Value::as_str) {
                                out.push(json!({"text": text}));
                            }
                        }
                        out
                    }
                    _ => vec![json!({"text": ""})],
                };
                contents.push(json!({
                    "role": gemini_role,
                    "parts": parts,
                }));
            }
        }

        let mut gen_cfg = serde_json::Map::new();
        if let Some(temp) = payload.get("temperature").and_then(Value::as_f64) {
            gen_cfg.insert("temperature".to_string(), json!(temp));
        }
        if let Some(top_p) = payload.get("top_p").and_then(Value::as_f64) {
            gen_cfg.insert("topP".to_string(), json!(top_p));
        }
        if let Some(top_k) = payload.get("top_k").and_then(Value::as_u64) {
            gen_cfg.insert("topK".to_string(), json!(top_k));
        }
        if let Some(max_tok) = payload
            .get("max_tokens")
            .or_else(|| payload.get("max_completion_tokens"))
            .and_then(Value::as_u64)
        {
            gen_cfg.insert("maxOutputTokens".to_string(), json!(max_tok));
        }
        if let Some(stop) = payload.get("stop") {
            if let Some(s) = stop.as_str() {
                gen_cfg.insert("stopSequences".to_string(), json!([s]));
            } else if stop.is_array() {
                gen_cfg.insert("stopSequences".to_string(), stop.clone());
            }
        }
        if payload.pointer("/response_format/type").and_then(Value::as_str) == Some("json_object") {
            gen_cfg.insert("responseMimeType".to_string(), json!("application/json"));
        }

        let mut req = json!({
            "contents": contents,
        });
        if !system_parts.is_empty() {
            req["systemInstruction"] = json!({"parts": system_parts});
        }
        if !gen_cfg.is_empty() {
            req["generationConfig"] = Value::Object(gen_cfg);
        }
        req
    }

    fn extract_candidate_text(raw: &Value) -> String {
        raw.pointer("/candidates/0/content/parts")
            .and_then(Value::as_array)
            .map(|parts| {
                parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default()
    }

    pub async fn chat_completion(
        http: &Client,
        spec: &ExternalEndpointSpec,
        payload: Value,
        stream: bool,
        lease: OwnedChatLease,
    ) -> Result<OpenAiChatResponse> {
        let model_slug = spec.remote_model.strip_prefix("models/").unwrap_or(&spec.remote_model);
        let base = spec.base_url.trim_end_matches('/');
        let url = if stream {
            format!("{base}/models/{model_slug}:streamGenerateContent?alt=sse")
        } else {
            format!("{base}/models/{model_slug}:generateContent")
        };
        let body = Self::build_request_body(&payload);
        let mut req = http
            .post(&url)
            .header("x-goog-api-key", &spec.api_key)
            .json(&body);
        for (k, v) in &spec.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let mut resp = req
            .send()
            .await
            .with_context(|| format!("Failed to reach Google Gemini at {base}"))?;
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
                            let text = Self::extract_candidate_text(&ev);
                            if !text.is_empty() {
                                let sse = build_openai_chunk_line(&local_model, &text, None);
                                if tx.send(Ok(Bytes::from(sse))).await.is_err() {
                                    return;
                                }
                            }
                        }
                    }
                }
                let end_sse = build_openai_chunk_line(&local_model, "", Some("stop"));
                let _ = tx.send(Ok(Bytes::from(end_sse))).await;
                let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
            });
            return Ok(OpenAiChatResponse::SseChannel { rx, lease });
        }

        let raw: Value = resp.json().await.context("Invalid JSON from Google Gemini")?;
        let text = Self::extract_candidate_text(&raw);
        let prompt_tokens = raw
            .pointer("/usageMetadata/promptTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let completion_tokens = raw
            .pointer("/usageMetadata/candidatesTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);

        Ok(OpenAiChatResponse::Json(json!({
            "id": format!("gemini-{}", chrono::Utc::now().timestamp_millis()),
            "object": "chat.completion",
            "created": chrono::Utc::now().timestamp(),
            "model": spec.local_model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
        })))
    }

    pub async fn embeddings(
        http: &Client,
        spec: &ExternalEndpointSpec,
        inputs: &[String],
    ) -> Result<Value> {
        let model_slug = spec.remote_model.strip_prefix("models/").unwrap_or(&spec.remote_model);
        let url = format!(
            "{}/models/{model_slug}:batchEmbedContents",
            spec.base_url.trim_end_matches('/')
        );
        let requests: Vec<Value> = inputs
            .iter()
            .map(|text| {
                json!({
                    "model": format!("models/{model_slug}"),
                    "content": {"parts": [{"text": text}]},
                })
            })
            .collect();
        let mut req = http
            .post(&url)
            .header("x-goog-api-key", &spec.api_key)
            .json(&json!({"requests": requests}));
        for (k, v) in &spec.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let resp = req.send().await?;
        let status = resp.status();
        let body: Value = resp.json().await?;
        if !status.is_success() {
            bail!("Google Gemini embeddings error ({status}): {body}");
        }
        let data: Vec<Value> = body
            .get("embeddings")
            .and_then(Value::as_array)
            .context("Gemini batchEmbedContents returned no 'embeddings' array")?
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                json!({
                    "object": "embedding",
                    "index": idx,
                    "embedding": item.get("values").cloned().unwrap_or_else(|| json!([])),
                })
            })
            .collect();
        Ok(json!({
            "object": "list",
            "model": spec.local_model_id,
            "data": data,
        }))
    }

    pub async fn list_models(http: &Client, base_url: &str, api_key: &str) -> Result<Vec<String>> {
        let url = format!("{}/models", base_url.trim_end_matches('/'));
        let resp = http
            .get(&url)
            .header("x-goog-api-key", api_key)
            .send()
            .await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("Failed to list Google models ({status}): {text}");
        }
        let body: Value = resp.json().await?;
        let mut ids: Vec<String> = body
            .get("models")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| {
                        m.get("name")
                            .and_then(Value::as_str)
                            .map(|s| s.strip_prefix("models/").unwrap_or(s).to_string())
                    })
                    .collect()
            })
            .unwrap_or_default();
        ids.sort();
        ids.dedup();
        Ok(ids)
    }
}
