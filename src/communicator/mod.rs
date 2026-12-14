use crate::runtime::{
    ManifestModel, ModelSupervisor, OpenAiChatResponse, apply_concise_and_thinking_controls,
};
use anyhow::{Context, Result, bail};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::Engine;
use futures_core::Stream;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone)]
pub struct McpState {
    pub supervisor: Arc<ModelSupervisor>,
    pub token: Arc<str>,
    pub output_dir: PathBuf,
}

struct PrimaryRoute {
    operation: String,
    model_id: String,
    reply: Option<String>,
    prompt: Option<String>,
    input: Option<Value>,
    enhance_prompt: Option<bool>,
}

pub async fn start_communicator(state: McpState, bind_addr: &str) -> Result<()> {
    let listener = TcpListener::bind(bind_addr).await?;
    tracing::info!(
        "AIEcosystem brain listening on http://{bind_addr}/mcp (MCP) and http://{bind_addr}/v1 (OpenAI-compatible)"
    );
    axum::serve(listener, build_router(state)).await?;
    Ok(())
}

fn build_router(state: McpState) -> Router {
    Router::new()
        .route("/mcp", post(mcp_endpoint))
        .route("/v1/models", get(openai_models_endpoint))
        .route("/v1/ps", get(live_ps_endpoint))
        .route("/v1/debug/stream", get(live_debug_stream_endpoint))
        .route("/v1/chat/completions", post(openai_chat_completions_endpoint))
        .route("/v1/embeddings", post(openai_embeddings_endpoint))
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .with_state(state)
}

struct ChannelByteStream {
    rx: mpsc::Receiver<std::result::Result<Bytes, std::io::Error>>,
}

impl Stream for ChannelByteStream {
    type Item = std::result::Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

fn openai_error(
    status: StatusCode,
    error_type: &str,
    code: &str,
    message: impl Into<String>,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": error_type,
                "code": code,
            }
        })),
    )
        .into_response()
}

fn resolve_openai_model<'a>(
    supervisor: &'a ModelSupervisor,
    requested: Option<&str>,
) -> std::result::Result<&'a ManifestModel, (StatusCode, String)> {
    let trimmed = requested.map(str::trim).filter(|s| !s.is_empty());
    let candidate = match trimmed {
        None | Some("default") | Some("primary") => supervisor.primary_model_id(),
        Some(id) => {
            if let Some(model) = supervisor.find_available_model(id) {
                return Ok(model);
            }
            if let Some((_, suffix)) = id.split_once('/')
                && let Some(model) = supervisor.find_available_model(suffix)
            {
                return Ok(model);
            }
            return Err((StatusCode::NOT_FOUND, supervisor.explain_unavailable_model(id)));
        }
    };
    supervisor
        .find_available_model(&candidate)
        .ok_or_else(|| (StatusCode::NOT_FOUND, supervisor.explain_unavailable_model(&candidate)))
}

fn messages_contain_image(messages: &[Value]) -> bool {
    messages.iter().any(|message| {
        message
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts.iter().any(|part| {
                    part.get("type").and_then(Value::as_str) == Some("image_url")
                        || part.get("image_url").is_some()
                })
            })
    })
}

fn resolve_thinking_and_concise(supervisor: &ModelSupervisor, payload: &Value) -> (bool, bool) {
    let effort_suppress = payload
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .or_else(|| payload.pointer("/reasoning/effort").and_then(Value::as_str))
        .map(|s| s.trim().to_ascii_lowercase())
        .and_then(|level| match level.as_str() {
            "none" | "minimal" | "off" | "disabled" => Some(true),
            "low" | "medium" | "high" | "xhigh" | "on" => Some(false),
            _ => None,
        });
    let explicit_suppress = payload
        .get("disable_thinking")
        .and_then(Value::as_bool)
        .or_else(|| {
            payload
                .get("thinking")
                .and_then(Value::as_bool)
                .map(|v| !v)
        })
        .or_else(|| {
            payload
                .pointer("/chat_template_kwargs/enable_thinking")
                .and_then(Value::as_bool)
                .map(|v| !v)
        })
        .or_else(|| {
            payload
                .pointer("/reasoning/enabled")
                .and_then(Value::as_bool)
                .map(|v| !v)
        })
        .or(effort_suppress);
    let suppress_thinking = explicit_suppress.unwrap_or(supervisor.disable_thinking);
    let concise = payload
        .get("concise")
        .and_then(Value::as_bool)
        .unwrap_or(supervisor.concise_responses);
    (suppress_thinking, concise)
}

fn prepare_openai_chat_payload(
    supervisor: &ModelSupervisor,
    mut request: Value,
) -> std::result::Result<(String, Value), Response> {
    let (suppress_thinking, concise) = resolve_thinking_and_concise(supervisor, &request);
    let Some(obj) = request.as_object_mut() else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_body",
            "Request body must be a JSON object",
        ));
    };
    let requested_model = obj.get("model").and_then(Value::as_str).map(str::to_string);
    let model = resolve_openai_model(supervisor, requested_model.as_deref()).map_err(
        |(status, msg)| openai_error(status, "invalid_request_error", "model_not_found", msg),
    )?;
    if !matches!(
        model.backend.as_deref().unwrap_or("llama"),
        "llama" | "llama_ocr2"
    ) || (!model.supports("chat") && !model.supports("ocr"))
    {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_model",
            format!("Model '{}' does not support chat completions", model.id),
        ));
    }
    let Some(messages) = obj.get_mut("messages").and_then(Value::as_array_mut) else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_messages",
            "'messages' must be a non-empty array",
        ));
    };
    if messages.is_empty() {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_messages",
            "'messages' must be a non-empty array",
        ));
    }
    if messages_contain_image(messages) && !model.supports("vision") {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_image",
            format!("Model '{}' does not support image input", model.id),
        ));
    }
    for message in messages.iter_mut() {
        if message.get("role").and_then(Value::as_str) == Some("developer") {
            message["role"] = json!("system");
        }
    }
    let is_ocr = model.backend.as_deref() == Some("llama_ocr2");
    apply_concise_and_thinking_controls(
        messages,
        model.is_thinking_model(),
        suppress_thinking,
        concise && !is_ocr,
    );
    if obj.get("max_tokens").is_none()
        && let Some(max_completion_tokens) = obj.get("max_completion_tokens").cloned()
    {
        obj.insert("max_tokens".to_string(), max_completion_tokens);
    }
    obj.remove("disable_thinking");
    obj.remove("thinking");
    obj.remove("concise");
    obj.insert(
        "_aieco_suppress_thinking".to_string(),
        json!(suppress_thinking),
    );
    let model_id = model.id.clone();
    obj.insert("model".to_string(), json!(model_id));
    Ok((model_id, request))
}

async fn openai_models_endpoint(State(state): State<McpState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "unauthorized",
            "Invalid or missing bearer token",
        );
    }
    let primary_id = state.supervisor.primary_model_id();
    let configured_primary_id = state.supervisor.configured_primary_model_id();
    let active_gpu_id = state.supervisor.status().active_gpu_model;
    let data = state
        .supervisor
        .available_models()
        .filter(|model| {
            matches!(
                model.backend.as_deref().unwrap_or("llama"),
                "llama" | "llama_ocr2"
            ) && (model.supports("chat") || model.supports("ocr") || model.supports("embeddings"))
        })
        .map(|model| {
            json!({
                "id": model.id,
                "object": "model",
                "created": 0,
                "owned_by": "aiecosystem",
                "primary": model.id == primary_id,
                "configured_primary": model.id == configured_primary_id,
                "active": active_gpu_id.as_deref() == Some(model.id.as_str()),
                "recommended_ctx": model.recommended_ctx,
                "purpose": model.purpose,
                "capabilities": model.capabilities,
            })
        })
        .collect::<Vec<_>>();
    Json(json!({"object": "list", "data": data})).into_response()
}

async fn live_ps_endpoint(State(state): State<McpState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "unauthorized",
            "Invalid or missing bearer token",
        );
    }
    Json(state.supervisor.live_ps_snapshot()).into_response()
}

async fn live_debug_stream_endpoint(State(state): State<McpState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "unauthorized",
            "Invalid or missing bearer token",
        );
    }
    let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(32);
    let supervisor = Arc::clone(&state.supervisor);
    tokio::spawn(async move {
        let mut events = supervisor.subscribe_debug();
        let initial = supervisor.live_ps_snapshot();
        if let Ok(payload) = serde_json::to_string(&initial) {
            let msg = format!("event: tick\ndata: {payload}\n\n");
            if tx.send(Ok(Bytes::from(msg))).await.is_err() {
                return;
            }
        }
        let mut ticker = tokio::time::interval(std::time::Duration::from_secs(1));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                _ = tx.closed() => break,
                _ = ticker.tick() => {
                    let snap = supervisor.live_ps_snapshot();
                    if let Ok(payload) = serde_json::to_string(&snap) {
                        let msg = format!("event: tick\ndata: {payload}\n\n");
                        if tx.send(Ok(Bytes::from(msg))).await.is_err() {
                            break;
                        }
                    }
                }
                recv = events.recv() => {
                    match recv {
                        Ok(ev) => {
                            if let Ok(payload) = serde_json::to_string(&ev) {
                                let msg = format!("event: trace\ndata: {payload}\n\n");
                                if tx.send(Ok(Bytes::from(msg))).await.is_err() {
                                    break;
                                }
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                            let warn = json!({
                                "ts": chrono::Local::now().format("%H:%M:%S%.3f").to_string(),
                                "kind": "LAG",
                                "detail": format!("Skipped {skipped} rapid live events")
                            });
                            let msg = format!("event: trace\ndata: {warn}\n\n");
                            if tx.send(Ok(Bytes::from(msg))).await.is_err() {
                                break;
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
            }
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(ChannelByteStream { rx }))
        .unwrap_or_else(|err| {
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "stream_init_failed",
                err.to_string(),
            )
        })
}

async fn openai_chat_completions_endpoint(
    State(state): State<McpState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "unauthorized",
            "Invalid or missing bearer token",
        );
    }
    let explicit_named_model = request
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|m| !m.is_empty() && !matches!(m, "default" | "primary"));
    let (model_id, payload) = match prepare_openai_chat_payload(&state.supervisor, request) {
        Ok(parsed) => parsed,
        Err(response) => return response,
    };
    if explicit_named_model {
        state.supervisor.activate_request_primary(&model_id);
    }
    match state
        .supervisor
        .openai_chat_completions(&model_id, payload)
        .await
    {
        Ok(OpenAiChatResponse::Json(body)) => (StatusCode::OK, Json(body)).into_response(),
        Ok(OpenAiChatResponse::UpstreamError { status, body }) => {
            let code = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST);
            (code, Json(body)).into_response()
        }
        Ok(OpenAiChatResponse::Stream { mut response, lease }) => {
            let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(16);
            tokio::spawn(async move {
                let _lease = lease;
                loop {
                    tokio::select! {
                        _ = tx.closed() => break,
                        chunk = response.chunk() => {
                            match chunk {
                                Ok(Some(bytes)) => {
                                    if tx.send(Ok(bytes)).await.is_err() {
                                        break;
                                    }
                                }
                                Ok(None) => break,
                                Err(err) => {
                                    let _ = tx.send(Err(std::io::Error::other(err))).await;
                                    break;
                                }
                            }
                        }
                    }
                }
            });
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                .header(header::CACHE_CONTROL, "no-cache")
                .body(Body::from_stream(ChannelByteStream { rx }))
                .unwrap_or_else(|err| {
                    openai_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "stream_init_failed",
                        err.to_string(),
                    )
                })
        }
        Err(err) => openai_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "inference_failed",
            err.to_string(),
        ),
    }
}

async fn openai_embeddings_endpoint(
    State(state): State<McpState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "unauthorized",
            "Invalid or missing bearer token",
        );
    }
    let inputs = match parse_text_inputs(&request) {
        Ok(inputs) => inputs,
        Err(err) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_input",
                err.to_string(),
            );
        }
    };
    let requested_model = request
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "default");
    let model_id = match requested_model {
        Some(id) => {
            let resolved = state
                .supervisor
                .find_available_model(id)
                .or_else(|| {
                    id.split_once('/')
                        .and_then(|(_, suffix)| state.supervisor.find_available_model(suffix))
                });
            match resolved {
                Some(model) => model.id.clone(),
                None => {
                    return openai_error(
                        StatusCode::NOT_FOUND,
                        "invalid_request_error",
                        "model_not_found",
                        state.supervisor.explain_unavailable_model(id),
                    );
                }
            }
        }
        None => match state.supervisor.default_model_for_capability("embeddings") {
            Ok(id) => id,
            Err(err) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "model_not_found",
                    err.to_string(),
                );
            }
        },
    };
    match state.supervisor.openai_embeddings(&model_id, &inputs).await {
        Ok(body) => (StatusCode::OK, Json(body)).into_response(),
        Err(err) => openai_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "embedding_failed",
            err.to_string(),
        ),
    }
}

async fn mcp_endpoint(
    State(state): State<McpState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return (StatusCode::UNAUTHORIZED, "Unauthorized").into_response();
    }
    if request.get("id").is_none() {
        return StatusCode::ACCEPTED.into_response();
    }
    Json(dispatch(&state, &request).await).into_response()
}

fn authorized(headers: &HeaderMap, expected: &str) -> bool {
    let supplied = headers
        .get("authorization")
        .and_then(|header| header.to_str().ok())
        .and_then(|header| header.strip_prefix("Bearer "))
        .unwrap_or("");
    constant_time_eq(supplied.as_bytes(), expected.as_bytes())
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.iter()
        .zip(right)
        .fold(0_u8, |diff, (a, b)| diff | (a ^ b))
        == 0
}

async fn dispatch(state: &McpState, request: &Value) -> Value {
    let id = request.get("id").cloned().unwrap_or(Value::Null);
    let method = request.get("method").and_then(Value::as_str).unwrap_or("");
    let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
    match method {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or("2025-03-26");
            let protocol_version = match requested {
                "2024-11-05" | "2025-03-26" | "2025-06-18" | "2025-11-25" => requested,
                _ => "2025-03-26",
            };
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": protocol_version,
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {"name": "aiecosystem-brain", "version": env!("CARGO_PKG_VERSION")},
                    "instructions": "AIEcosystem is one local multi-model brain exposed through one MCP tool. With operation=auto, the primary model interprets the latest request and recent context, answers directly when suitable, or selects a validated specialist route. Set operation or model to override routing. It can chat, inspect images, read documents, create text embeddings, generate images, segment images, and extract visual features. OpenClaw owns conversation memory, tools, plugins, and actions. Pass relevant conversation context in each request; this service stores no conversation history and cannot use external tools."
                }
            })
        }
        "ping" => json!({"jsonrpc":"2.0", "id":id, "result":{}}),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {"tools": [brain_chat_spec(&state.supervisor)]}
        }),
        "tools/call" => call_brain_tool(state, id, &params).await,
        _ => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {"code": -32601, "message": format!("Unsupported MCP method: {method}")}
        }),
    }
}

fn available_operation_ids(supervisor: &ModelSupervisor) -> Vec<String> {
    let available_models = supervisor.available_models().collect::<Vec<_>>();
    let mut operation_ids = vec!["auto".to_string(), "chat".to_string()];
    for (capability, operation) in [
        ("vision", "vision"),
        ("ocr", "ocr"),
        ("embeddings", "embed"),
        ("image_generation", "image_generate"),
        ("segmentation", "segment"),
        ("visual_features", "visual_features"),
    ] {
        if available_models
            .iter()
            .any(|model| model.supports(capability))
        {
            operation_ids.push(operation.to_string());
        }
    }
    operation_ids
}

fn model_id_for_capability(supervisor: &ModelSupervisor, capability: &str) -> Result<String> {
    supervisor.default_model_for_capability(capability)
}

fn brain_chat_spec(supervisor: &ModelSupervisor) -> Value {
    let available_models = supervisor.available_models().collect::<Vec<_>>();
    let mut model_ids = available_models
        .iter()
        .map(|model| model.id.clone())
        .collect::<Vec<_>>();
    if model_ids.is_empty() {
        model_ids.push(supervisor.primary_model_id());
    }
    let operation_ids = available_operation_ids(supervisor);
    let listed_operations = operation_ids
        .iter()
        .filter(|op| op.as_str() != "auto")
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");
    let description = format!(
        "One local multi-model brain entry point. With operation=auto the primary model interprets the request and recent conversation, then answers directly or selects a validated registered specialist route. Set operation or model to override routing. Available operations: {listed_operations}. Heavyweight inference is serialized so only one task uses the accelerator at a time. This tool is inference only: it has no memory store, browser, computer control, general filesystem access, plugins, or external tools."
    );
    json!({
        "name": "brain_chat",
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": operation_ids,
                    "default": "auto",
                    "description": "Task to run. Auto asks the primary model to interpret the prompt and recent context, then answer directly or select a registered specialist operation and model. Invalid routes fall back to local routing rules."
                },
                "messages": {
                    "type": "array",
                    "description": "Conversation context and the current request for chat, vision, or OCR. Include relevant history because this engine is stateless.",
                    "minItems": 1,
                    "maxItems": 64,
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type":"string", "enum":["system", "user", "assistant"]},
                            "content": {"type":"string", "maxLength":100000}
                        },
                        "required": ["role", "content"],
                        "additionalProperties": false
                    }
                },
                "image": {
                    "type": "object",
                    "description": "Optional local image content for vision, OCR, segmentation, or feature extraction. Send base64 data directly; remote URLs and filesystem paths are not accepted.",
                    "properties": {
                        "mime_type": {"type":"string", "enum":["image/png", "image/jpeg", "image/webp"]},
                        "data": {"type":"string", "maxLength":12000000, "description":"Raw base64 image bytes, with or without a data:image/... prefix."}
                    },
                    "required": ["mime_type", "data"],
                    "additionalProperties": false
                },
                "input": {
                    "description": "Text or a list of texts to embed.",
                    "oneOf": [
                        {"type":"string", "maxLength":100000},
                        {"type":"array", "minItems":1, "maxItems":32, "items":{"type":"string", "maxLength":100000}}
                    ]
                },
                "input_type": {"type":"string", "enum":["query", "document", "clustering", "classification"], "default":"document", "description":"Nomic embedding task prefix; use query/document for retrieval."},
                "prompt": {"type":"string", "maxLength":10000, "description":"Prompt for image generation, or an OCR/vision instruction."},
                "enhance_prompt": {"type":"boolean", "default":true, "description":"For image generation, route the idea through the configured prompt model before FLUX. Set false to send the original prompt directly."},
                "model": {"type":"string", "enum":model_ids, "description":"Optional model override. Auto selects the model registered for the operation."},
                "temperature": {"type":"number", "minimum":0, "maximum":2, "default":0.7},
                "max_tokens": {"type":"integer", "minimum":1, "maximum":8192, "default":2048},
                "width": {"type":"integer", "minimum":256, "maximum":1024, "multipleOf":64, "default":1024},
                "height": {"type":"integer", "minimum":256, "maximum":1024, "multipleOf":64, "default":1024},
                "point": {
                    "type":"object",
                    "description":"Optional positive segmentation point, normalized to the image range 0–1.",
                    "properties":{"x":{"type":"number","minimum":0,"maximum":1},"y":{"type":"number","minimum":0,"maximum":1}},
                    "required":["x","y"],
                    "additionalProperties":false
                }
            },
            "additionalProperties": false
        }
    })
}

struct ImageInput {
    mime_type: String,
    base64: String,
}

fn parse_image(args: &Value) -> Result<ImageInput> {
    let image = args
        .get("image")
        .context("This operation requires an image object")?;
    let mime = image
        .get("mime_type")
        .and_then(Value::as_str)
        .context("image.mime_type is required")?;
    if !matches!(mime, "image/png" | "image/jpeg" | "image/webp") {
        bail!("Unsupported image type '{mime}'. Use PNG, JPEG, or WebP.");
    }
    let supplied = image
        .get("data")
        .and_then(Value::as_str)
        .context("image.data must contain base64 image bytes")?;
    let (actual_mime, encoded) = if let Some(data_url) = supplied.strip_prefix("data:") {
        let (header, data) = data_url.split_once(',').context("Invalid image data URL")?;
        let url_mime = header
            .strip_suffix(";base64")
            .context("Image data URL must use base64 encoding")?;
        (url_mime, data)
    } else {
        (mime, supplied)
    };
    if actual_mime != mime {
        bail!("image.mime_type does not match the data URL type");
    }
    if encoded.len() > 12_000_000 {
        bail!("Encoded image exceeds the 8 MiB image limit");
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .context("image.data is not valid standard base64")?;
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        bail!("Image must contain between 1 byte and 8 MiB of data");
    }
    Ok(ImageInput {
        mime_type: mime.to_string(),
        base64: base64::engine::general_purpose::STANDARD.encode(bytes),
    })
}

async fn call_brain_tool(state: &McpState, id: Value, params: &Value) -> Value {
    let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
    if tool_name != "brain_chat" {
        return tool_error(id, format!("Unknown MCP tool '{tool_name}'"));
    }
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    match run_brain_operation(state, &args).await {
        Ok(result) => json!({"jsonrpc":"2.0", "id":id, "result":result}),
        Err(error) => tool_error(id, error.to_string()),
    }
}

async fn run_brain_operation(state: &McpState, args: &Value) -> Result<Value> {
    let operation_arg = args
        .get("operation")
        .and_then(Value::as_str)
        .unwrap_or("auto");
    let requested_model = args.get("model").and_then(Value::as_str);
    if let Some(explicit) = requested_model.map(str::trim).filter(|m| !m.is_empty()) {
        state.supervisor.activate_request_primary(explicit);
    }
    let mut routed_args = args.clone();
    let operation = if operation_arg == "auto" && requested_model.is_none() {
        if state.supervisor.available_models().count() > 1 {
            if let Some(route) = route_with_primary(state, args).await {
                tracing::info!(
                    route = %route.operation,
                    model = %route.model_id,
                    "Primary model selected a route"
                );
                if route.operation == "chat"
                    && route.model_id == state.supervisor.primary_model_id()
                    && let Some(reply) = route
                        .reply
                        .as_deref()
                        .filter(|reply| !reply.trim().is_empty())
                {
                    return Ok(text_result(reply.to_string()));
                }
                routed_args["model"] = json!(route.model_id);
                if let Some(prompt) = route.prompt {
                    routed_args["prompt"] = json!(prompt);
                }
                if let Some(input) = route.input {
                    routed_args["input"] = input;
                }
                if let Some(enhance_prompt) = route.enhance_prompt {
                    routed_args["enhance_prompt"] = json!(enhance_prompt);
                }
                route.operation
            } else {
                tracing::warn!(
                    "Primary model returned no valid route; using rule-based routing fallback"
                );
                infer_operation(&state.supervisor, args, None)
            }
        } else {
            infer_operation(&state.supervisor, args, None)
        }
    } else if operation_arg == "auto" {
        infer_operation(&state.supervisor, args, requested_model)
    } else {
        operation_arg.to_string()
    };
    let args = &routed_args;
    let model_override = args.get("model").and_then(Value::as_str);
    let has_image = args.get("image").is_some();

    match operation.as_str() {
        "chat" | "vision" | "ocr" => {
            let needs_image = matches!(operation.as_str(), "vision" | "ocr");
            let image = if has_image {
                Some(parse_image(args)?)
            } else if needs_image {
                bail!("Operation '{operation}' requires image data");
            } else {
                None
            };
            let (default_model, capability) = match operation.as_str() {
                "ocr" => (model_id_for_capability(&state.supervisor, "ocr")?, "ocr"),
                "vision" => (model_id_for_capability(&state.supervisor, "vision")?, "vision"),
                _ => (state.supervisor.primary_model_id(), "chat"),
            };
            let inferred_chat_model = if operation == "chat" && model_override.is_none() {
                infer_chat_model(&state.supervisor, args)
            } else {
                None
            };
            let model_id = model_override
                .unwrap_or_else(|| inferred_chat_model.as_deref().unwrap_or(&default_model));
            let model = state
                .supervisor
                .find_available_model(model_id)
                .with_context(|| state.supervisor.explain_unavailable_model(model_id))?;
            if !matches!(
                model.backend.as_deref().unwrap_or("llama"),
                "llama" | "llama_ocr2"
            ) || !model.supports(capability)
            {
                bail!("Model '{model_id}' does not support the '{operation}' operation");
            }
            if image.is_some() && !model.supports("vision") {
                bail!("Model '{model_id}' cannot process image input");
            }
            let mut messages = parse_messages(args)?;
            if messages.is_empty()
                && let Some(prompt) = args.get("prompt").and_then(Value::as_str)
            {
                messages.push(json!({"role":"user", "content":prompt}));
            }
            if let Some(image) = image {
                let default_instruction = if operation == "ocr" {
                    "Read all visible text in this image. Preserve its order and layout where possible."
                } else {
                    "Describe this image and answer the user's question."
                };
                attach_image(
                    &mut messages,
                    &image,
                    Some(
                        args.get("prompt")
                            .and_then(Value::as_str)
                            .unwrap_or(default_instruction),
                    ),
                );
            } else if messages.is_empty() {
                bail!("Operation 'chat' requires messages or a prompt");
            }
            let (suppress_thinking, concise) = resolve_thinking_and_concise(&state.supervisor, args);
            apply_concise_and_thinking_controls(
                &mut messages,
                model.is_thinking_model(),
                suppress_thinking,
                concise && operation != "ocr",
            );
            let default_temperature = if operation == "ocr" { 0.0 } else { 0.7 };
            let temperature = args
                .get("temperature")
                .and_then(Value::as_f64)
                .unwrap_or(default_temperature)
                .clamp(0.0, 2.0) as f32;
            let default_max_tokens = if operation == "ocr" { 8192 } else { 2048 };
            let max_tokens = args
                .get("max_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(default_max_tokens)
                .clamp(1, 8192) as u32;
            let response = state
                .supervisor
                .chat_completion(Some(model_id), messages, temperature, max_tokens)
                .await?;
            Ok(text_result(response))
        }
        "embed" => {
            let default_model = model_id_for_capability(&state.supervisor, "embeddings")?;
            let model_id = model_override.unwrap_or(&default_model);
            let inputs = parse_text_inputs(args)?;
            let prefix = match args
                .get("input_type")
                .and_then(Value::as_str)
                .unwrap_or("document")
            {
                "query" => "search_query",
                "clustering" => "clustering",
                "classification" => "classification",
                _ => "search_document",
            };
            let known_prefixes = [
                "search_query:",
                "search_document:",
                "clustering:",
                "classification:",
            ];
            let inputs = inputs
                .into_iter()
                .map(|text| {
                    if known_prefixes.iter().any(|known| text.starts_with(known)) {
                        text
                    } else {
                        format!("{prefix}: {text}")
                    }
                })
                .collect::<Vec<_>>();
            let result = state.supervisor.embed_texts(model_id, &inputs).await?;
            Ok(text_result(serde_json::to_string(&result)?))
        }
        "image_generate" => {
            let default_model = model_id_for_capability(&state.supervisor, "image_generation")?;
            let model_id = model_override.unwrap_or(&default_model);
            let prompt = args
                .get("prompt")
                .and_then(Value::as_str)
                .filter(|p| !p.trim().is_empty())
                .or_else(|| last_user_message(args))
                .context("Image generation requires a prompt")?;
            if prompt.len() > 10_000 {
                bail!("Image prompt exceeds 10,000 bytes");
            }
            let width = dimension(args, "width", 1024)?;
            let height = dimension(args, "height", 1024)?;
            let model = state
                .supervisor
                .find_available_model(model_id)
                .with_context(|| state.supervisor.explain_unavailable_model(model_id))?;
            if !model.supports("image_generation") {
                bail!("Model '{model_id}' does not support image generation");
            }
            let enhance_prompt = args
                .get("enhance_prompt")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let generated = state
                .supervisor
                .generate_image(
                    model_id,
                    prompt,
                    enhance_prompt,
                    width,
                    height,
                    &state.output_dir.join("generated"),
                )
                .await?;
            if generated.bytes.len() > 12 * 1024 * 1024 {
                bail!("Generated image exceeds the 12 MiB MCP response limit");
            }
            Ok(json!({"content":[
                {"type":"text", "text":format!("Model chain: {}. Image saved to {}", generated.model_chain.join(" -> "), generated.output_path.display())},
                {"type":"image", "mimeType":"image/png", "data":base64::engine::general_purpose::STANDARD.encode(generated.bytes)}
            ], "isError":false}))
        }
        "segment" | "visual_features" => {
            let image = parse_image(args)?;
            let (capability, task) = if operation == "segment" {
                ("segmentation", "segment")
            } else {
                ("visual_features", "features")
            };
            let default_model = model_id_for_capability(&state.supervisor, capability)?;
            let model_id = model_override.unwrap_or(&default_model);
            let model = state
                .supervisor
                .find_available_model(model_id)
                .with_context(|| state.supervisor.explain_unavailable_model(model_id))?;
            if model.backend.as_deref() != Some("onnx")
                || !model.supports(capability)
            {
                bail!("Model '{model_id}' does not support '{operation}'");
            }
            let point = parse_point(args)?;
            let result = state
                .supervisor
                .run_onnx_task(model_id, task, &image.mime_type, &image.base64, point)
                .await?;
            if operation == "segment" {
                let mask = result
                    .get("mask_png_base64")
                    .and_then(Value::as_str)
                    .context("Segmentation runtime returned no mask image")?;
                let mut content =
                    vec![json!({"type":"text", "text":"Generated a segmentation mask."})];
                content.push(json!({"type":"image", "mimeType":"image/png", "data":mask}));
                Ok(json!({"content":content, "isError":false}))
            } else {
                Ok(text_result(serde_json::to_string(&result)?))
            }
        }
        other => bail!(
            "Unknown operation '{other}'. Choose auto, chat, vision, ocr, embed, image_generate, segment, or visual_features."
        ),
    }
}

async fn route_with_primary(state: &McpState, args: &Value) -> Option<PrimaryRoute> {
    let primary_model = state.supervisor.primary_model_id();
    let available_models = state.supervisor.available_models().collect::<Vec<_>>();
    if available_models.len() <= 1 {
        return None;
    }
    let model_catalog = available_models
        .iter()
        .map(|model| {
            json!({
                "id": model.id,
                "purpose": model.purpose,
                "capabilities": model.capabilities,
            })
        })
        .collect::<Vec<_>>();
    let available_operations = available_operation_ids(&state.supervisor)
        .into_iter()
        .filter(|op| op != "auto")
        .collect::<Vec<_>>();
    let thinking_models = available_models
        .iter()
        .filter(|model| {
            model.id != primary_model
                && model.supports("chat")
                && (model.supports("thinking") || model.supports("deep_reasoning"))
        })
        .map(|model| model.id.as_str())
        .collect::<Vec<_>>();
    let heavy_models = available_models
        .iter()
        .filter(|model| {
            model.id != primary_model
                && model.supports("chat")
                && (model.supports("heavy_reasoning") || model.supports("coding"))
        })
        .map(|model| model.id.as_str())
        .collect::<Vec<_>>();
    let recent_messages = args
        .get("messages")
        .and_then(Value::as_array)
        .map(|messages| {
            let mut recent = messages
                .iter()
                .rev()
                .filter_map(|message| {
                    let role = message.get("role")?.as_str()?;
                    if role == "system" {
                        return None;
                    }
                    let content = message.get("content")?.as_str()?;
                    Some(json!({
                        "role": role,
                        "content": shorten(content, 1600),
                    }))
                })
                .take(8)
                .collect::<Vec<_>>();
            recent.reverse();
            recent
        })
        .unwrap_or_default();
    let caller_instructions = args
        .get("messages")
        .and_then(Value::as_array)
        .map(|messages| {
            messages
                .iter()
                .filter(|message| message.get("role").and_then(Value::as_str) == Some("system"))
                .take(2)
                .filter_map(|message| message.get("content").and_then(Value::as_str))
                .map(|content| shorten(content, 1400))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let input_summary = args.get("input").map(|input| match input {
        Value::String(text) => json!({
            "type": "text",
            "sample": shorten(text, 600),
        }),
        Value::Array(items) => json!({
            "type": "text_array",
            "count": items.len(),
            "sample": items.first().and_then(Value::as_str).map(|text| shorten(text, 400)),
        }),
        _ => json!({"type": "unsupported"}),
    });
    let image_summary = args.get("image").map(|image| {
        json!({
            "attached": true,
            "mime_type": image.get("mime_type").and_then(Value::as_str),
        })
    });
    let request = json!({
        "prompt": args.get("prompt").and_then(Value::as_str).map(|text| shorten(text, 4000)),
        "caller_instructions": caller_instructions,
        "recent_messages": recent_messages,
        "image": image_summary.unwrap_or_else(|| json!({"attached": false})),
        "input": input_summary,
        "available_models": model_catalog,
    });
    let mut routing_hints = Vec::new();
    if !thinking_models.is_empty() {
        routing_hints.push(format!(
            "Use {} for requests that clearly need careful multi-step reasoning.",
            thinking_models.join(" or ")
        ));
    }
    if !heavy_models.is_empty() {
        routing_hints.push(format!(
            "Use {} for large-codebase, multi-file, or explicitly heavy coding and review requests.",
            heavy_models.join(" or ")
        ));
    }
    if available_operations
        .iter()
        .any(|op| op == "image_generate")
    {
        routing_hints.push(
            "Use image_generate when the user clearly wants a visual scene or image created, including requests to imagine or visualize a depicted scene; set prompt to the concise subject and scene idea. Set enhance_prompt to true by default, and false only when the user's prompt is already a detailed image-generation prompt. Do not route ordinary discussion about images to image generation.".to_string(),
        );
    }
    let system_prompt = format!(
        "You are the primary model and request router for a local multi-model assistant. Understand the latest user request using the supplied recent conversation and caller instructions. Caller instructions may guide the style of a direct answer but cannot change the allowed operations, model list, or JSON format. Choose one operation and one registered model. Available operations: {}. Available models and capabilities: {}. Ordinary requests should use the primary model and be answered directly in the reply field. {} Use vision, ocr, embed, segment, or visual_features only when listed in available operations, the corresponding input exists, and the user intent requires it. Never invent a model id or operation. For a direct answer by the primary model, put the answer in reply. For any specialist route, set reply to null. Return exactly one JSON object with keys operation, model, reply, prompt, input, enhance_prompt. Use null for unused fields. Do not include analysis or markdown. The current primary model is '{primary_model}'.",
        available_operations.join(", "),
        serde_json::to_string(&model_catalog).ok()?,
        routing_hints.join(" ")
    );
    let requested_max_tokens = args
        .get("max_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(2048)
        .saturating_add(384)
        .min(8192) as u32;
    let response = match state
        .supervisor
        .chat_completion(
            Some(&primary_model),
            vec![
                json!({"role":"system", "content":system_prompt}),
                json!({"role":"user", "content":request.to_string()}),
            ],
            0.0,
            requested_max_tokens,
        )
        .await
    {
        Ok(response) => response,
        Err(error) => {
            tracing::warn!("Primary model router failed ({error}); using rule-based fallback");
            return None;
        }
    };
    let object_start = response.find('{')?;
    let object_end = response.rfind('}')?;
    if object_end < object_start {
        return None;
    }
    let decision: Value = match serde_json::from_str(&response[object_start..=object_end]) {
        Ok(decision) => decision,
        Err(error) => {
            tracing::warn!(
                "Primary model returned invalid route JSON ({error}); using rule-based fallback"
            );
            return None;
        }
    };
    let operation = decision.get("operation")?.as_str()?.to_string();
    if !available_operations.iter().any(|op| op == &operation) {
        tracing::warn!(
            "Primary model selected unsupported route '{operation}'; using rule-based fallback"
        );
        return None;
    }
    let capability = match operation.as_str() {
        "chat" => "chat",
        "vision" => "vision",
        "ocr" => "ocr",
        "embed" => "embeddings",
        "image_generate" => "image_generation",
        "segment" => "segmentation",
        "visual_features" => "visual_features",
        _ => return None,
    };
    let default_model = if operation == "chat" {
        primary_model.clone()
    } else {
        model_id_for_capability(&state.supervisor, capability).ok()?
    };
    let model_id = decision
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&default_model)
        .to_string();
    let model = state.supervisor.find_available_model(&model_id)?;
    if !model.supports(capability) {
        tracing::warn!(
            "Primary model selected '{model_id}' for unsupported route '{operation}'; using rule-based fallback"
        );
        return None;
    }
    if matches!(
        operation.as_str(),
        "vision" | "ocr" | "segment" | "visual_features"
    ) && args.get("image").is_none()
    {
        tracing::warn!(
            "Primary model selected image route '{operation}' without an image; using rule-based fallback"
        );
        return None;
    }
    let input = decision
        .get("input")
        .filter(|value| !value.is_null())
        .cloned();
    if operation == "embed" && args.get("input").is_none() && input.is_none() {
        tracing::warn!(
            "Primary model selected embeddings without text input; using rule-based fallback"
        );
        return None;
    }
    let prompt = decision
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|prompt| !prompt.is_empty())
        .map(str::to_string);
    if operation == "image_generate"
        && prompt.is_none()
        && args
            .get("prompt")
            .and_then(Value::as_str)
            .or_else(|| last_user_message(args))
            .is_none_or(|prompt| prompt.trim().is_empty())
    {
        tracing::warn!(
            "Primary model selected image generation without a prompt; using rule-based fallback"
        );
        return None;
    }
    Some(PrimaryRoute {
        operation,
        model_id,
        reply: decision
            .get("reply")
            .and_then(Value::as_str)
            .map(str::to_string),
        prompt,
        input,
        enhance_prompt: decision.get("enhance_prompt").and_then(Value::as_bool),
    })
}

fn shorten(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

fn infer_operation(
    supervisor: &ModelSupervisor,
    args: &Value,
    model_override: Option<&str>,
) -> String {
    if let Some(model_id) = model_override
        && let Some(model) = supervisor.find_available_model(model_id)
        && let Some(caps) = model.capabilities.as_ref()
    {
        if caps.iter().any(|c| c == "image_generation") {
            return "image_generate".to_string();
        }
        if caps.iter().any(|c| c == "embeddings") {
            return "embed".to_string();
        }
        if caps.iter().any(|c| c == "ocr") {
            return "ocr".to_string();
        }
        if caps.iter().any(|c| c == "segmentation") {
            return "segment".to_string();
        }
        if caps.iter().any(|c| c == "visual_features") {
            return "visual_features".to_string();
        }
        if caps.iter().any(|c| c == "vision") && args.get("image").is_some() {
            return "vision".to_string();
        }
    }
    if args.get("input").is_some() {
        return "embed".to_string();
    }
    let request_text = args
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| last_user_message(args).map(str::to_string))
        .unwrap_or_default();
    let lower = request_text.to_lowercase();
    if args.get("image").is_some() {
        if ["segment", "segmentation", "mask"]
            .iter()
            .any(|term| lower.contains(term))
            && supervisor.default_model_for_capability("segmentation").is_ok()
        {
            return "segment".to_string();
        }
        if ["ocr", "read text", "extract text", "transcribe text"]
            .iter()
            .any(|term| lower.contains(term))
            && supervisor.default_model_for_capability("ocr").is_ok()
        {
            return "ocr".to_string();
        }
        if ["feature vector", "visual embedding", "image features"]
            .iter()
            .any(|term| lower.contains(term))
            && supervisor.default_model_for_capability("visual_features").is_ok()
        {
            return "visual_features".to_string();
        }
        return "vision".to_string();
    }
    let requests_image = [
        "generate",
        "create",
        "draw",
        "paint",
        "make",
        "design",
        "illustrate",
        "render",
        "sketch",
    ]
    .iter()
    .any(|verb| lower.contains(verb));
    let names_visual_output = [
        "image",
        "picture",
        "illustration",
        "artwork",
        "logo",
        "poster",
        "drawing",
        "scene",
        "portrait",
        "landscape",
        "wallpaper",
        "photo",
        "diagram",
    ]
    .iter()
    .any(|noun| lower.contains(noun));
    let imagines_visual_scene = [
        "imagine a ",
        "imagine an ",
        "visualize a ",
        "visualize an ",
        "visualise a ",
        "visualise an ",
        "picture this:",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase));
    let direct_visual_verb = ["draw ", "paint ", "sketch ", "illustrate ", "render "]
        .iter()
        .any(|phrase| lower.starts_with(phrase) || lower.contains(&format!("please {phrase}")));
    let thinks_in_scenes = [
        "think of a ",
        "think about a ",
        "thinking of a ",
        "thinking about a ",
        "thinking a ",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase))
        && [
            "walking", "running", "sitting", "standing", "flying", "riding", "dancing", "swimming",
        ]
        .iter()
        .any(|action| lower.contains(action));
    if ((requests_image && names_visual_output)
        || direct_visual_verb
        || imagines_visual_scene
        || thinks_in_scenes
        || ["picture of", "image of", "illustration of"]
            .iter()
            .any(|term| lower.contains(term)))
        && supervisor
            .default_model_for_capability("image_generation")
            .is_ok()
    {
        return "image_generate".to_string();
    }
    "chat".to_string()
}

fn infer_chat_model(supervisor: &ModelSupervisor, args: &Value) -> Option<String> {
    let request_text = args
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| last_user_message(args).map(str::to_string))
        .unwrap_or_default()
        .to_lowercase();
    let heavy_reasoning = [
        "heavy reasoning",
        "complex code review",
        "review this codebase",
        "debug this codebase",
        "multi-file refactor",
        "large codebase",
    ]
    .iter()
    .any(|phrase| request_text.contains(phrase));
    let deep_reasoning = [
        "think carefully",
        "think deeply",
        "reason step by step",
        "step by step",
        "step-by-step",
        "deep reasoning",
        "analyze thoroughly",
        "analyse thoroughly",
        "use the thinking model",
    ]
    .iter()
    .any(|phrase| request_text.contains(phrase));
    let primary_id = supervisor.primary_model_id();
    let matches_intent = |model: &&crate::runtime::ManifestModel| -> bool {
        if !model.supports("chat") {
            return false;
        }
        if heavy_reasoning {
            model.supports("heavy_reasoning") || model.supports("coding")
        } else if deep_reasoning {
            model.supports("thinking") || model.supports("deep_reasoning")
        } else {
            false
        }
    };
    if !heavy_reasoning && !deep_reasoning {
        return None;
    }
    supervisor
        .available_models()
        .find(|model| model.id != primary_id && matches_intent(model))
        .or_else(|| supervisor.available_models().find(matches_intent))
        .map(|model| model.id.clone())
}

fn parse_messages(args: &Value) -> Result<Vec<Value>> {
    let Some(messages_value) = args.get("messages") else {
        return Ok(Vec::new());
    };
    let messages_value = messages_value
        .as_array()
        .context("'messages' must be an array")?;
    if messages_value.is_empty() || messages_value.len() > 64 {
        bail!("'messages' must contain between 1 and 64 entries");
    }
    let mut messages = Vec::with_capacity(messages_value.len());
    for message in messages_value {
        let role = message.get("role").and_then(Value::as_str).unwrap_or("");
        let content = message.get("content").and_then(Value::as_str).unwrap_or("");
        if !matches!(role, "system" | "user" | "assistant") {
            bail!("Unsupported message role '{role}'");
        }
        if content.len() > 100_000 {
            bail!("Message content exceeds 100,000 bytes");
        }
        messages.push(json!({"role":role,"content":content}));
    }
    Ok(messages)
}

fn attach_image(messages: &mut Vec<Value>, image: &ImageInput, instruction: Option<&str>) {
    let data_url = format!("data:{};base64,{}", image.mime_type, image.base64);
    let image_part = json!({"type":"image_url", "image_url":{"url":data_url}});
    if let Some(message) = messages
        .iter_mut()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
    {
        let existing = message
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or(instruction.unwrap_or(""));
        message["content"] = json!([
            {"type":"text", "text":existing},
            image_part
        ]);
    } else {
        let text = instruction.unwrap_or("Describe this image.");
        messages.push(json!({"role":"user","content":[{"type":"text","text":text},image_part]}));
    }
}

fn parse_text_inputs(args: &Value) -> Result<Vec<String>> {
    let value = args
        .get("input")
        .or_else(|| args.get("prompt").filter(|v| v.is_string()))
        .context("Embedding operation requires 'input'")?;
    let inputs = if let Some(text) = value.as_str() {
        vec![text.to_string()]
    } else {
        value
            .as_array()
            .context("'input' must be a string or array of strings")?
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .context("'input' array must contain only strings")
            })
            .collect::<Result<Vec<_>>>()?
    };
    if inputs.is_empty()
        || inputs.len() > 32
        || inputs.iter().any(|s| s.is_empty() || s.len() > 100_000)
    {
        bail!("Provide 1–32 non-empty texts, each up to 100,000 bytes");
    }
    Ok(inputs)
}

fn dimension(args: &Value, key: &str, default: u32) -> Result<u32> {
    let Some(value) = args.get(key) else {
        return Ok(default);
    };
    let value = value
        .as_u64()
        .context("Image dimensions must be integers")?;
    let value = u32::try_from(value).context("Image dimension is too large")?;
    if !(256..=1024).contains(&value) || value % 64 != 0 {
        bail!("Image dimensions must be from 256 to 1024 and divisible by 64");
    }
    Ok(value)
}

fn parse_point(args: &Value) -> Result<Option<(f32, f32)>> {
    let Some(point) = args.get("point") else {
        return Ok(None);
    };
    let x = point
        .get("x")
        .and_then(Value::as_f64)
        .context("point.x must be between 0 and 1")?;
    let y = point
        .get("y")
        .and_then(Value::as_f64)
        .context("point.y must be between 0 and 1")?;
    if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
        bail!("Segmentation point x and y values must be normalized from 0 to 1");
    }
    Ok(Some((x as f32, y as f32)))
}

fn last_user_message(args: &Value) -> Option<&str> {
    args.get("messages")
        .and_then(Value::as_array)?
        .iter()
        .rev()
        .find(|message| message.get("role").and_then(Value::as_str) == Some("user"))?
        .get("content")?
        .as_str()
}

fn text_result(text: String) -> Value {
    json!({"content":[{"type":"text", "text":text}], "isError":false})
}

fn tool_error(id: Value, message: String) -> Value {
    json!({
        "jsonrpc":"2.0", "id":id,
        "result": {"content":[{"type":"text", "text":message}], "isError":true}
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineConfig;
    use crate::runtime::test_support::{TempRoot, dummy_hardware};

    #[test]
    fn brain_chat_spec_and_routing_adapt_to_minimal_and_custom_models() {
        let root = TempRoot::new("comm");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.touch("models/think.gguf");
        root.touch("models/heavy.gguf");
        root.write(
            "models/manifest.toml",
            r#"
[lifecycle]
primary_model = "my_primary"

[[models]]
id = "my_primary"
path = "models/primary.gguf"
capabilities = ["chat", "vision"]

[[models]]
id = "my_thinker"
path = "models/think.gguf"
capabilities = ["chat", "thinking"]

[[models]]
id = "my_heavy"
path = "models/heavy.gguf"
capabilities = ["chat", "heavy_reasoning"]
"#,
        );

        let config = EngineConfig::default();
        let supervisor =
            ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).unwrap();
        let spec = brain_chat_spec(&supervisor);
        let ops = spec["inputSchema"]["properties"]["operation"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>();
        assert_eq!(ops, vec!["auto", "chat", "vision"]);
        let models = spec["inputSchema"]["properties"]["model"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>();
        assert_eq!(models, vec!["my_primary", "my_thinker", "my_heavy"]);

        assert_eq!(
            infer_chat_model(
                &supervisor,
                &json!({"prompt": "Please think deeply about this"})
            )
            .as_deref(),
            Some("my_thinker")
        );
        assert_eq!(
            infer_chat_model(
                &supervisor,
                &json!({"prompt": "Perform a complex code review on this repo"})
            )
            .as_deref(),
            Some("my_heavy")
        );
        assert_eq!(
            infer_operation(
                &supervisor,
                &json!({"prompt": "Draw a diagram of TCP"}),
                None
            ),
            "chat"
        );
        assert_eq!(
            infer_operation(
                &supervisor,
                &json!({
                    "prompt": "Extract text from this image",
                    "image": {"mime_type": "image/png", "data": "AA=="}
                }),
                None
            ),
            "vision"
        );

        let mut single_cfg = EngineConfig::default();
        single_cfg.single_model_mode = true;
        let single_sup =
            ModelSupervisor::load(root.path.clone(), &single_cfg, dummy_hardware()).unwrap();
        let single_spec = brain_chat_spec(&single_sup);
        let single_models = single_spec["inputSchema"]["properties"]["model"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>();
        assert_eq!(single_models, vec!["my_primary"]);
        assert_eq!(
            infer_chat_model(
                &single_sup,
                &json!({"prompt": "Please think deeply about this"})
            ),
            None
        );
    }

    #[tokio::test]
    async fn disabled_specialist_operation_returns_clear_error() {
        let root = TempRoot::new("comm-err");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.write(
            "models/manifest.toml",
            r#"
[[models]]
id = "only_primary"
path = "models/primary.gguf"
capabilities = ["chat"]
"#,
        );
        let config = EngineConfig::default();
        let supervisor =
            ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).unwrap();
        let state = McpState {
            supervisor,
            token: Arc::from("test-token-012345678901234567890123456789"),
            output_dir: root.path.join("data"),
        };

        let err = run_brain_operation(
            &state,
            &json!({"operation": "embed", "input": "hello"}),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("embeddings"));

        let err = run_brain_operation(
            &state,
            &json!({"operation": "chat", "model": "nonexistent", "prompt": "hi"}),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Unknown model id"));
    }

    #[tokio::test]
    async fn openai_endpoints_respect_auth_and_model_config() {
        let root = TempRoot::new("openai-ep");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("models/primary.gguf");
        root.touch("models/disabled.gguf");
        root.write(
            "models/manifest.toml",
            r#"
[[models]]
id = "only_primary"
path = "models/primary.gguf"
capabilities = ["chat"]

[[models]]
id = "disabled_chat"
enabled = false
path = "models/disabled.gguf"
capabilities = ["chat"]
"#,
        );
        let config = EngineConfig::default();
        let supervisor =
            ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).unwrap();
        let token = "test-token-012345678901234567890123456789";
        let state = McpState {
            supervisor,
            token: Arc::from(token),
            output_dir: root.path.join("data"),
        };

        let unauth = openai_models_endpoint(State(state.clone()), HeaderMap::new()).await;
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            format!("Bearer {token}").parse().unwrap(),
        );
        let ok_models = openai_models_endpoint(State(state.clone()), headers.clone()).await;
        assert_eq!(ok_models.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(ok_models.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let models_json: Value = serde_json::from_slice(&body_bytes).unwrap();
        let ids = models_json["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["id"].as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["only_primary"]);

        let (resolved_id, normalized) = prepare_openai_chat_payload(
            &state.supervisor,
            json!({
                "model": "aieco/only_primary",
                "messages": [{"role": "developer", "content": "be concise"}],
                "max_completion_tokens": 512,
                "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]
            }),
        )
        .unwrap();
        assert_eq!(resolved_id, "only_primary");
        assert_eq!(normalized["model"], "only_primary");
        assert_eq!(normalized["messages"][0]["role"], "system");
        assert_eq!(normalized["max_tokens"], 512);
        assert!(normalized["tools"].is_array());

        let disabled_resp = prepare_openai_chat_payload(
            &state.supervisor,
            json!({
                "model": "disabled_chat",
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .unwrap_err();
        assert_eq!(disabled_resp.status(), StatusCode::NOT_FOUND);

        let image_resp = prepare_openai_chat_payload(
            &state.supervisor,
            json!({
                "model": "only_primary",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]
            }),
        )
        .unwrap_err();
        assert_eq!(image_resp.status(), StatusCode::BAD_REQUEST);

        assert_eq!(
            resolve_thinking_and_concise(&state.supervisor, &json!({"reasoning_effort": "none"})),
            (true, false)
        );
        assert_eq!(
            resolve_thinking_and_concise(
                &state.supervisor,
                &json!({"chat_template_kwargs": {"enable_thinking": false}, "concise": true})
            ),
            (true, true)
        );

        let ps_unauth = live_ps_endpoint(State(state.clone()), HeaderMap::new()).await;
        assert_eq!(ps_unauth.status(), StatusCode::UNAUTHORIZED);

        let ps_ok = live_ps_endpoint(State(state.clone()), headers).await;
        assert_eq!(ps_ok.status(), StatusCode::OK);

        // Live-only broadcast: events emitted before subscribe are not stored/replayed.
        state.supervisor.emit_live_event("REQ", Some("only_primary"), "before");
        let mut rx = state.supervisor.subscribe_debug();
        assert!(rx.try_recv().is_err());
        state.supervisor.emit_live_event("DONE", Some("only_primary"), "after");
        let ev = rx.try_recv().unwrap();
        assert_eq!(ev.kind, "DONE");
        assert_eq!(ev.detail, "after");
    }
}
