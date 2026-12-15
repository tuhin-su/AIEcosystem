use super::{ExternalEndpointSpec, sanitize_chat_payload};
use crate::config::ExternalProviderKind;
use crate::runtime::{OpenAiChatResponse, OwnedChatLease};
use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde_json::{Value, json};

/// Shared HTTP adapter for OpenAI-compatible vendors (NVIDIA NIM, OpenRouter, OpenAI, Groq, Together, DeepSeek, Mistral, Custom).
pub struct OpenAiCompatAdapter;

impl OpenAiCompatAdapter {
    pub async fn chat_completion(
        http: &Client,
        spec: &ExternalEndpointSpec,
        mut payload: Value,
        stream: bool,
        lease: OwnedChatLease,
    ) -> Result<OpenAiChatResponse> {
        sanitize_chat_payload(&mut payload, &spec.remote_model, stream);
        let url = format!("{}/chat/completions", spec.base_url.trim_end_matches('/'));
        let mut req = http.post(&url).bearer_auth(&spec.api_key).json(&payload);
        if spec.kind == ExternalProviderKind::OpenRouter {
            req = req
                .header("HTTP-Referer", "https://aiecosystem.local")
                .header("X-Title", "AIEcosystem");
        }
        for (k, v) in &spec.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let resp = req
            .send()
            .await
            .with_context(|| format!("Failed to reach {} at {}", spec.provider_name, url))?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let raw = resp.text().await.unwrap_or_default();
            let body = serde_json::from_str::<Value>(&raw).unwrap_or_else(|_| {
                json!({
                    "error": {
                        "message": raw,
                        "type": "upstream_provider_error",
                        "provider": spec.provider_name,
                    }
                })
            });
            return Ok(OpenAiChatResponse::UpstreamError { status, body });
        }
        if stream {
            return Ok(OpenAiChatResponse::Stream {
                response: resp,
                lease,
            });
        }
        let mut body: Value = resp
            .json()
            .await
            .with_context(|| format!("Invalid JSON response from {}", spec.provider_name))?;
        body["model"] = json!(spec.local_model_id);
        Ok(OpenAiChatResponse::Json(body))
    }

    pub async fn embeddings(
        http: &Client,
        spec: &ExternalEndpointSpec,
        inputs: &[String],
    ) -> Result<Value> {
        let url = format!("{}/embeddings", spec.base_url.trim_end_matches('/'));
        let mut req = http
            .post(&url)
            .bearer_auth(&spec.api_key)
            .json(&json!({
                "model": spec.remote_model,
                "input": inputs,
            }));
        for (k, v) in &spec.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let resp = req
            .send()
            .await
            .with_context(|| format!("Failed to reach {} embeddings endpoint", spec.provider_name))?;
        let status = resp.status();
        let body: Value = resp.json().await?;
        if !status.is_success() {
            bail!(
                "{} embeddings error ({status}): {}",
                spec.provider_name,
                body
            );
        }
        Ok(body)
    }

    pub async fn list_models(
        http: &Client,
        kind: ExternalProviderKind,
        base_url: &str,
        api_key: &str,
    ) -> Result<Vec<String>> {
        let url = format!("{}/models", base_url.trim_end_matches('/'));
        let mut req = http.get(&url).bearer_auth(api_key);
        if kind == ExternalProviderKind::OpenRouter {
            req = req.header("X-Title", "AIEcosystem");
        }
        let resp = req.send().await?;
        let status = resp.status();
        let body: Value = resp.json().await?;
        if !status.is_success() {
            bail!("Failed to list models ({status}): {body}");
        }
        let items = body
            .get("data")
            .and_then(Value::as_array)
            .or_else(|| body.as_array());
        let mut ids: Vec<String> = items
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
