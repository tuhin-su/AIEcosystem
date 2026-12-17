mod server;

pub use server::{ApiServer, ApiState};

use crate::runtime::{
    EmbeddingOptions, ImageGenerationOptions, ManifestModel, ModelSupervisor, OnnxTaskOptions,
    OpenAiChatResponse, apply_concise_and_thinking_controls, parse_lora_list_value,
};
use anyhow::{Context, Result, bail};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Query, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use base64::Engine;
use futures_core::Stream;
use serde_json::{Value, json};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use tokio::sync::mpsc;

const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;
const MAX_INLINE_IMAGE_BYTES: usize = 12 * 1024 * 1024;

pub async fn start_communicator(state: ApiState, bind_addr: &str) -> Result<()> {
    ApiServer::new(state).start(bind_addr).await
}

pub(crate) fn build_router(state: ApiState) -> Router {
    let mut router = Router::new();
    if state.api_config.openai_enabled {
        router = router
            // OpenAI-compatible REST API
            .route("/v1/models", get(openai_models_endpoint))
            .route("/v1/models/minmap", get(models_minmap_endpoint))
            .route("/v1/models/pull", post(models_pull_endpoint))
            .route("/v1/models/download", post(models_pull_endpoint))
            .route("/v1/ps", get(live_ps_endpoint))
            .route("/v1/brain/topology", get(brain_topology_endpoint))
            .route(
                "/v1/brain/soul",
                get(soul_get_endpoint).post(soul_set_endpoint),
            )
            .route("/v1/brain/soul/remember", post(soul_remember_endpoint))
            .route("/v1/brain/soul/memory", delete(soul_clear_memory_endpoint))
            .route("/v1/logs", get(logs_get_endpoint).delete(logs_clear_endpoint))
            .route("/v1/logs/config", post(logs_config_endpoint))
            .route("/v1/config/reload", post(config_reload_endpoint))
            .route("/v1/debug/stream", get(live_debug_stream_endpoint))
            .route("/v1/chat/completions", post(openai_chat_completions_endpoint))
            .route("/v1/embeddings", post(openai_embeddings_endpoint))
            .route("/v1/images/generations", post(images_generate_endpoint))
            .route("/v1/images/edits", post(images_generate_endpoint))
            .route("/v1/images/loras", get(images_loras_endpoint))
            .route("/v1/images/loras/import", post(images_loras_import_endpoint))
            .route("/v1/images/upscale", post(images_upscale_endpoint))
            .route("/v1/images/segment", post(images_segment_endpoint))
            .route("/v1/images/features", post(images_features_endpoint))
            .route("/v1/ocr", post(images_ocr_endpoint));
    }
    if state.api_config.ollama_enabled {
        router = router
            // Ollama-compatible REST API
            .route("/api/version", get(ollama_version_endpoint))
            .route("/api/tags", get(ollama_tags_endpoint))
            .route("/api/ps", get(ollama_ps_endpoint))
            .route("/api/show", post(ollama_show_endpoint))
            .route("/api/chat", post(ollama_chat_endpoint))
            .route("/api/generate", post(ollama_generate_endpoint))
            .route("/api/embed", post(ollama_embed_endpoint))
            .route("/api/embeddings", post(ollama_embed_endpoint))
            .route("/api/images/generate", post(images_generate_endpoint))
            .route("/api/upscale", post(images_upscale_endpoint))
            .route("/api/images/upscale", post(images_upscale_endpoint))
            .route("/api/images/segment", post(images_segment_endpoint))
            .route("/api/images/features", post(images_features_endpoint));
    }
    router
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

fn api_error(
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

fn unauthorized_response() -> Response {
    api_error(
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        "unauthorized",
        "Invalid or missing bearer token",
    )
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

fn resolve_requested_model(
    supervisor: &ModelSupervisor,
    requested: Option<&str>,
) -> std::result::Result<ManifestModel, (StatusCode, String)> {
    if !supervisor.brain_config().enabled {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "Brain core is disabled in config.json (brain.enabled = false)".to_string(),
        ));
    }
    let trimmed = requested.map(str::trim).filter(|s| !s.is_empty());
    let candidate = match trimmed {
        None | Some("default") | Some("primary") => supervisor.primary_model_id(),
        Some(id) => {
            if let Some(model) = supervisor.find_available_runtime_model(id) {
                return Ok(model);
            }
            if let Some((_, suffix)) = id.split_once('/')
                && let Some(model) = supervisor.find_available_runtime_model(suffix)
            {
                return Ok(model);
            }
            return Err((StatusCode::NOT_FOUND, supervisor.explain_unavailable_model(id)));
        }
    };
    supervisor
        .find_available_runtime_model(&candidate)
        .ok_or_else(|| (StatusCode::NOT_FOUND, supervisor.explain_unavailable_model(&candidate)))
}

fn resolve_capability_model(
    supervisor: &ModelSupervisor,
    requested: Option<&str>,
    capability: &str,
) -> std::result::Result<ManifestModel, Response> {
    if !supervisor.brain_config().enabled {
        return Err(api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "brain_disabled",
            "Brain core is disabled in config.json (brain.enabled = false)",
        ));
    }
    let model = match requested.map(str::trim).filter(|s| !s.is_empty() && *s != "default") {
        Some(id) => resolve_requested_model(supervisor, Some(id))
            .map_err(|(status, msg)| api_error(status, "invalid_request_error", "model_not_found", msg))?,
        None => {
            let default_id = supervisor.default_model_for_capability(capability).map_err(|err| {
                api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "model_not_found",
                    err.to_string(),
                )
            })?;
            supervisor
                .find_available_runtime_model(&default_id)
                .ok_or_else(|| {
                    api_error(
                        StatusCode::NOT_FOUND,
                        "invalid_request_error",
                        "model_not_found",
                        supervisor.explain_unavailable_model(&default_id),
                    )
                })?
        }
    };
    if !model.supports(capability) {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_model",
            format!("Model '{}' does not support '{capability}'", model.id),
        ));
    }
    Ok(model)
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
                .get("think")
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
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_body",
            "Request body must be a JSON object",
        ));
    };
    let requested_model = obj.get("model").and_then(Value::as_str).map(str::to_string);
    let model = resolve_requested_model(supervisor, requested_model.as_deref()).map_err(
        |(status, msg)| {
            let (err_type, code) = if status == StatusCode::SERVICE_UNAVAILABLE {
                ("server_error", "brain_disabled")
            } else {
                ("invalid_request_error", "model_not_found")
            };
            api_error(status, err_type, code, msg)
        },
    )?;
    if !matches!(
        model.backend.as_deref().unwrap_or("llama"),
        "llama" | "llama_ocr2" | "external"
    ) || (!model.supports("chat") && !model.supports("ocr"))
    {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_model",
            format!("Model '{}' does not support chat completions", model.id),
        ));
    }
    let Some(messages) = obj.get_mut("messages").and_then(Value::as_array_mut) else {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_messages",
            "'messages' must be a non-empty array",
        ));
    };
    if messages.is_empty() {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_messages",
            "'messages' must be a non-empty array",
        ));
    }
    if messages_contain_image(messages) {
        if !supervisor.brain_config().vision {
            return Err(api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "module_disabled",
                "Vision module is disabled in config.json",
            ));
        }
        if !model.supports("vision") {
            return Err(api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_image",
                format!("Model '{}' does not support image input", model.id),
            ));
        }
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
    obj.remove("think");
    obj.remove("concise");
    obj.insert(
        "_aieco_suppress_thinking".to_string(),
        json!(suppress_thinking),
    );
    let model_id = model.id.clone();
    obj.insert("model".to_string(), json!(model_id));
    Ok((model_id, request))
}

async fn openai_models_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let primary_id = state.supervisor.primary_model_id();
    let configured_primary_id = state.supervisor.configured_primary_model_id();
    let active_gpu_id = state.supervisor.status().active_gpu_model;
    let data = state
        .supervisor
        .available_runtime_models()
        .into_iter()
        .map(|model| {
            json!({
                "id": model.id,
                "object": "model",
                "created": 0,
                "owned_by": if model.is_external() {
                    model.provider.as_deref().unwrap_or("external")
                } else {
                    "aiecosystem"
                },
                "backend": model.backend.as_deref().unwrap_or("llama"),
                "provider": model.provider,
                "remote_model": model.remote_model,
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

async fn brain_topology_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    (StatusCode::OK, Json(state.supervisor.brain_topology_json())).into_response()
}

async fn images_loras_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    (
        StatusCode::OK,
        Json(json!({"object": "list", "data": state.supervisor.all_available_loras_json()})),
    )
        .into_response()
}

async fn images_loras_import_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let Some(source) = body
        .get("source")
        .or_else(|| body.get("path"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_source",
            "'source' file path is required",
        );
    };
    let id = body.get("id").and_then(Value::as_str);
    let purpose = body.get("purpose").and_then(Value::as_str);
    let force = body.get("force").and_then(Value::as_bool).unwrap_or(false);
    let cfg_path = state.supervisor.config_path_snapshot();
    match crate::model_package::import_lora_file(
        &state.supervisor.root_dir,
        &cfg_path,
        std::path::Path::new(source),
        id,
        purpose,
        force,
    ) {
        Ok(lora) => {
            let _ = state.supervisor.reload_brain_config(&cfg_path);
            (StatusCode::OK, Json(json!({"ok": true, "lora": lora}))).into_response()
        }
        Err(err) => api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "lora_import_failed",
            err.to_string(),
        ),
    }
}

async fn models_minmap_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let cfg_path = state.supervisor.config_path_snapshot();
    match crate::hf_minmap::minmap_status_json(&state.supervisor.root_dir, &cfg_path) {
        Ok(map) => (StatusCode::OK, Json(map)).into_response(),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "minmap_load_failed",
            err.to_string(),
        ),
    }
}

async fn models_pull_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let Some(target) = body
        .get("target")
        .or_else(|| body.get("model"))
        .or_else(|| body.get("repo"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_target",
            "'target' (minmap alias or Hugging Face repo) is required",
        );
    };
    let force = body.get("force").and_then(Value::as_bool).unwrap_or(false);
    let cfg_path = state.supervisor.config_path_snapshot();
    let norm_target = target.to_ascii_lowercase();
    if matches!(
        norm_target.as_str(),
        "default" | "defaults" | "all-default" | "all_default" | "all-loras" | "all_loras"
    ) {
        return match crate::hf_minmap::pull_batch_from_minmap(
            &state.supervisor.root_dir,
            &cfg_path,
            &norm_target,
            force,
        )
        .await
        {
            Ok(results) => {
                let _ = state.supervisor.reload_brain_config(&cfg_path);
                (
                    StatusCode::OK,
                    Json(json!({"ok": true, "results": results, "result": results.first()})),
                )
                    .into_response()
            }
            Err(err) => api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "hf_pull_failed",
                err.to_string(),
            ),
        };
    }
    let capabilities = body
        .get("capabilities")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty());
    let opts = crate::hf_minmap::HfPullOptions {
        target: target.to_string(),
        file: body.get("file").and_then(Value::as_str).map(str::to_string),
        id: body.get("id").and_then(Value::as_str).map(str::to_string),
        kind: body.get("kind").and_then(Value::as_str).map(str::to_string),
        quant: body.get("quant").and_then(Value::as_str).map(str::to_string),
        purpose: body.get("purpose").and_then(Value::as_str).map(str::to_string),
        capabilities,
        ctx: body.get("ctx").and_then(Value::as_u64).map(|v| v as u32),
        gpu_layers: body
            .get("gpu_layers")
            .and_then(Value::as_i64)
            .map(|v| v as i32),
        primary: body.get("primary").and_then(Value::as_bool).unwrap_or(false),
        force: body.get("force").and_then(Value::as_bool).unwrap_or(false),
    };
    let cfg_path = state.supervisor.config_path_snapshot();
    match crate::hf_minmap::pull_from_minmap_or_hf(&state.supervisor.root_dir, &cfg_path, opts).await
    {
        Ok(result) => {
            let _ = state.supervisor.reload_brain_config(&cfg_path);
            (StatusCode::OK, Json(json!({"ok": true, "result": result}))).into_response()
        }
        Err(err) => api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "hf_pull_failed",
            err.to_string(),
        ),
    }
}

async fn soul_get_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    (StatusCode::OK, Json(state.supervisor.soul_snapshot_json())).into_response()
}

async fn soul_set_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let Some(content) = body
        .get("soul_md")
        .or_else(|| body.get("content"))
        .and_then(Value::as_str)
    else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_soul_content",
            "'soul_md' string is required",
        );
    };
    match state.supervisor.write_soul(content) {
        Ok(_) => (StatusCode::OK, Json(state.supervisor.soul_snapshot_json())).into_response(),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "soul_write_failed",
            err.to_string(),
        ),
    }
}

async fn soul_remember_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let note = body
        .get("note")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if note.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_note",
            "'note' must be a non-empty string",
        );
    }
    let kind = body
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("reflection");
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| state.supervisor.primary_model_id());
    match state.supervisor.remember_soul_note(kind, &model, note) {
        Ok(entry) => (
            StatusCode::OK,
            Json(json!({
                "added": entry.is_some(),
                "entry": entry,
                "memories": state.supervisor.soul_memories(),
            })),
        )
            .into_response(),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "soul_memory_failed",
            err.to_string(),
        ),
    }
}

async fn soul_clear_memory_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    match state.supervisor.clear_soul_memory() {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({
                "cleared": true,
                "memories": state.supervisor.soul_memories(),
            })),
        )
            .into_response(),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "soul_memory_clear_failed",
            err.to_string(),
        ),
    }
}

#[derive(serde::Deserialize)]
struct LogsQuery {
    lines: Option<usize>,
}

async fn logs_get_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Query(query): Query<LogsQuery>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let limit = query.lines.unwrap_or(100);
    match state.supervisor.log_snapshot_json(limit) {
        Ok(snap) => (StatusCode::OK, Json(snap)).into_response(),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "logs_read_failed",
            err.to_string(),
        ),
    }
}

async fn logs_config_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let cfg_path = state.supervisor.root_dir.join("config/config.json");
    match state.supervisor.update_log_settings(&cfg_path, &body) {
        Ok(snap) => (StatusCode::OK, Json(snap)).into_response(),
        Err(err) => api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_log_config",
            err.to_string(),
        ),
    }
}

async fn logs_clear_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    match state.supervisor.clear_logs() {
        Ok(()) => (StatusCode::OK, Json(json!({ "cleared": true }))).into_response(),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "logs_clear_failed",
            err.to_string(),
        ),
    }
}

async fn config_reload_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let cfg_path = state.supervisor.root_dir.join("config/config.json");
    match state.supervisor.reload_brain_config(&cfg_path) {
        Ok(brain) => (StatusCode::OK, Json(json!({ "reloaded": true, "brain": brain }))).into_response(),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "config_reload_failed",
            err.to_string(),
        ),
    }
}

async fn live_ps_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    Json(state.supervisor.live_ps_snapshot()).into_response()
}

async fn live_debug_stream_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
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
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "stream_init_failed",
                err.to_string(),
            )
        })
}

async fn openai_chat_completions_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let explicit_named_model = request
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|m| !m.is_empty() && !matches!(m, "default" | "primary"));
    let (model_id, mut payload) = match prepare_openai_chat_payload(&state.supervisor, request) {
        Ok(parsed) => parsed,
        Err(response) => return response,
    };
    if let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "_aieco_source".to_string(),
            json!("API /v1/chat/completions"),
        );
    }
    let was_stream = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if explicit_named_model {
        state.supervisor.activate_request_primary(&model_id);
    }
    match state
        .supervisor
        .openai_chat_completions(&model_id, payload)
        .await
    {
        Ok(OpenAiChatResponse::Json(body)) if was_stream => {
            let content = body
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or("");
            let id = body
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("chatcmpl-aieco");
            let created = body.get("created").and_then(Value::as_u64).unwrap_or(0);
            let mut chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": content},
                    "finish_reason": "stop"
                }]
            });
            if let Some(chain) = body.get("aieco_delegation_chain") {
                chunk["aieco_delegation_chain"] = chain.clone();
            }
            let sse = format!("data: {chunk}\n\ndata: [DONE]\n\n");
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                .header(header::CACHE_CONTROL, "no-cache")
                .body(Body::from(sse))
                .unwrap_or_else(|err| {
                    api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "stream_init_failed",
                        err.to_string(),
                    )
                })
        }
        Ok(OpenAiChatResponse::Json(body)) => (StatusCode::OK, Json(body)).into_response(),
        Ok(OpenAiChatResponse::UpstreamError { status, body }) => {
            let code = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST);
            (code, Json(body)).into_response()
        }
        Ok(OpenAiChatResponse::SseChannel { mut rx, lease }) => {
            let (tx, out_rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(16);
            tokio::spawn(async move {
                let _lease = lease;
                while let Some(item) = rx.recv().await {
                    if tx.send(item).await.is_err() {
                        break;
                    }
                }
            });
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                .header(header::CACHE_CONTROL, "no-cache")
                .body(Body::from_stream(ChannelByteStream { rx: out_rx }))
                .unwrap_or_else(|err| {
                    api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "stream_init_failed",
                        err.to_string(),
                    )
                })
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
                    api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "stream_init_failed",
                        err.to_string(),
                    )
                })
        }
        Err(err) => api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "inference_failed",
            err.to_string(),
        ),
    }
}

async fn openai_embeddings_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let inputs = match parse_text_inputs(&request) {
        Ok(inputs) => inputs,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_input",
                err.to_string(),
            );
        }
    };
    let requested_model = request.get("model").and_then(Value::as_str);
    let model = match resolve_capability_model(&state.supervisor, requested_model, "embeddings") {
        Ok(model) => model,
        Err(resp) => return resp,
    };
    let emb_opts = match parse_embedding_options(&request) {
        Ok(opts) => opts,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_embedding_options",
                err.to_string(),
            );
        }
    };
    match state
        .supervisor
        .openai_embeddings_with_flow(&model.id, &inputs, &emb_opts, "API /v1/embeddings")
        .await
    {
        Ok(body) => (StatusCode::OK, Json(body)).into_response(),
        Err(err) => api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "embedding_failed",
            err.to_string(),
        ),
    }
}

// ---------------------------------------------------------------------------
// Image REST APIs (Generation, 8K Upscale, Segmentation, Visual Features)
// ---------------------------------------------------------------------------

async fn images_generate_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let Some(prompt) = request
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|p| !p.is_empty())
    else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_prompt",
            "Image generation requires a non-empty 'prompt'",
        );
    };
    if prompt.len() > 10_000 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "prompt_too_long",
            "Image prompt exceeds 10,000 bytes",
        );
    }
    let (width, height) = match parse_generation_size(&request) {
        Ok(dims) => dims,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_size",
                err.to_string(),
            );
        }
    };
    let requested_model = request.get("model").and_then(Value::as_str);
    let model =
        match resolve_capability_model(&state.supervisor, requested_model, "image_generation") {
            Ok(model) => model.clone(),
            Err(resp) => return resp,
        };
    let gen_opts = match parse_image_generation_options(&request) {
        Ok(opts) => opts,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_image",
                err.to_string(),
            );
        }
    };
    let enhance_prompt = request
        .get("enhance_prompt")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| {
            gen_opts.ref_images_base64.is_empty() && gen_opts.init_image_base64.is_none()
        });
    match state
        .supervisor
        .generate_image_with_flow(
            &model.id,
            prompt,
            enhance_prompt,
            width,
            height,
            &state.supervisor.media_output_dir("generated"),
            &gen_opts,
            "API /v1/images/generations",
            None,
        )
        .await
    {
        Ok(generated) => {
            if generated.bytes.len() > MAX_INLINE_IMAGE_BYTES {
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    "server_error",
                    "response_too_large",
                    "Generated image exceeds the 12 MiB response limit",
                );
            }
            let persisted = generated.output_path.is_some();
            (
                StatusCode::OK,
                Json(json!({
                    "created": chrono::Utc::now().timestamp(),
                    "model": model.id,
                    "model_chain": generated.model_chain,
                    "output_path": generated.output_path,
                    "stored_in": if persisted { "disk" } else { "ram" },
                    "persisted_to_disk": persisted,
                    "width": width,
                    "height": height,
                    "data": [{
                        "b64_json": base64::engine::general_purpose::STANDARD.encode(generated.bytes),
                    }]
                })),
            )
                .into_response()
        }
        Err(err) => api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "image_generation_failed",
            err.to_string(),
        ),
    }
}

async fn images_upscale_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let image = match parse_image(&request) {
        Ok(img) => img,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_image",
                err.to_string(),
            );
        }
    };
    let requested_model = request.get("model").and_then(Value::as_str);
    let model = match resolve_capability_model(&state.supervisor, requested_model, "upscale") {
        Ok(model) => model.clone(),
        Err(resp) => return resp,
    };
    if model.backend.as_deref() != Some("stable_diffusion") {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_model",
            format!("Model '{}' does not support image upscaling", model.id),
        );
    }
    let target_8k = request
        .get("target_8k")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| request_mentions_8k(&request));
    let repeats = request
        .get("upscale_repeats")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .clamp(1, 2) as u32;
    let tile_size = request
        .get("upscale_tile_size")
        .and_then(Value::as_u64)
        .unwrap_or(128)
        .clamp(64, 512) as u32;

    match state
        .supervisor
        .upscale_image_with_flow(
            &model.id,
            &image.base64,
            target_8k,
            repeats,
            tile_size,
            &state.supervisor.media_output_dir("upscaled"),
            "API /v1/images/upscale",
            None,
        )
        .await
    {
        Ok(upscaled) => {
            let mut data = Vec::new();
            let mut preview_mime = "image/png";
            if let Some((mime_type, preview_bytes)) =
                encode_upscale_preview(&upscaled.bytes, MAX_INLINE_IMAGE_BYTES)
            {
                preview_mime = mime_type;
                data.push(json!({
                    "b64_json": base64::engine::general_purpose::STANDARD.encode(preview_bytes),
                    "mime_type": mime_type,
                }));
            }
            let persisted = upscaled.output_path.is_some();
            (
                StatusCode::OK,
                Json(json!({
                    "created": chrono::Utc::now().timestamp(),
                    "model": model.id,
                    "input_width": upscaled.input_width,
                    "input_height": upscaled.input_height,
                    "output_width": upscaled.output_width,
                    "output_height": upscaled.output_height,
                    "output_bytes": upscaled.bytes.len(),
                    "output_path": upscaled.output_path,
                    "stored_in": if persisted { "disk" } else { "ram" },
                    "persisted_to_disk": persisted,
                    "preview_mime_type": preview_mime,
                    "data": data,
                })),
            )
                .into_response()
        }
        Err(err) => api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "upscale_failed",
            err.to_string(),
        ),
    }
}

async fn images_ocr_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let requested_model = request.get("model").and_then(Value::as_str);
    let model = match resolve_capability_model(&state.supervisor, requested_model, "ocr") {
        Ok(m) => m.clone(),
        Err(resp) => return resp,
    };
    let prompt = request
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Extract all text accurately as markdown.");
    let mut img_parts = Vec::new();
    if let Some(arr) = request.get("images").and_then(Value::as_array) {
        for item in arr {
            match decode_image_value(item) {
                Ok(img) => img_parts.push(img),
                Err(err) => {
                    return api_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_image",
                        err.to_string(),
                    );
                }
            }
        }
    }
    if img_parts.is_empty() {
        match parse_image(&request) {
            Ok(img) => img_parts.push(img),
            Err(err) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_image",
                    err.to_string(),
                );
            }
        }
    }
    let mut parts = vec![json!({"type": "text", "text": prompt})];
    for img in img_parts {
        parts.push(json!({
            "type": "image_url",
            "image_url": {"url": format!("data:{};base64,{}", img.mime_type, img.base64)}
        }));
    }
    let mut payload = json!({
        "model": model.id,
        "messages": [{"role": "user", "content": parts}],
        "stream": false,
        "top_p": request.get("top_p").cloned().unwrap_or_else(|| json!(1.0)),
        "min_p": request.get("min_p").cloned().unwrap_or_else(|| json!(0.0)),
        "repeat_penalty": request.get("repeat_penalty").cloned().unwrap_or_else(|| json!(1.0)),
        "_aieco_source": "API /v1/ocr",
    });
    if let Some(temp) = request.get("temperature") {
        payload["temperature"] = temp.clone();
    }
    if let Some(max_tok) = request.get("max_tokens") {
        payload["max_tokens"] = max_tok.clone();
    }
    if let Some(soul) = request.get("soul") {
        payload["soul"] = soul.clone();
    }
    if let Some(brain) = request.get("internal_brain") {
        payload["internal_brain"] = brain.clone();
    }
    match state.supervisor.openai_chat_completions(&model.id, payload).await {
        Ok(OpenAiChatResponse::Json(body)) => (StatusCode::OK, Json(body)).into_response(),
        Ok(OpenAiChatResponse::UpstreamError { status, body }) => {
            (StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY), Json(body)).into_response()
        }
        Ok(_) => api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "ocr_failed",
            "Unexpected streaming response for OCR endpoint",
        ),
        Err(err) => api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "ocr_failed",
            err.to_string(),
        ),
    }
}

async fn images_segment_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    run_onnx_api_endpoint(&state, &request, "segmentation", "segment").await
}

async fn images_features_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    run_onnx_api_endpoint(&state, &request, "visual_features", "features").await
}

async fn run_onnx_api_endpoint(
    state: &ApiState,
    request: &Value,
    capability: &str,
    task: &str,
) -> Response {
    let image = match parse_image(request) {
        Ok(img) => img,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_image",
                err.to_string(),
            );
        }
    };
    let point = match parse_point(request) {
        Ok(point) => point,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_point",
                err.to_string(),
            );
        }
    };
    let requested_model = request.get("model").and_then(Value::as_str);
    let model = match resolve_capability_model(&state.supervisor, requested_model, capability) {
        Ok(model) => model.clone(),
        Err(resp) => return resp,
    };
    if model.backend.as_deref() != Some("onnx") {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_model",
            format!("Model '{}' is not configured for ONNX '{task}'", model.id),
        );
    }
    let onnx_opts = parse_onnx_options(request, point);
    let source = if task == "segment" || task == "segmentation" {
        "API /v1/images/segment"
    } else {
        "API /v1/images/features"
    };
    match state
        .supervisor
        .run_onnx_task_with_flow(
            &model.id,
            task,
            &image.mime_type,
            &image.base64,
            &onnx_opts,
            source,
            None,
        )
        .await
    {
        Ok(mut result) => {
            if let Some(obj) = result.as_object_mut() {
                obj.insert("model".to_string(), json!(model.id));
            }
            (StatusCode::OK, Json(result)).into_response()
        }
        Err(err) => api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "onnx_failed",
            err.to_string(),
        ),
    }
}

// ---------------------------------------------------------------------------
// Ollama-Compatible REST API (/api/*)
// ---------------------------------------------------------------------------

async fn ollama_version_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    Json(json!({ "version": env!("CARGO_PKG_VERSION") })).into_response()
}

async fn ollama_tags_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let primary_id = state.supervisor.primary_model_id();
    let models = state
        .supervisor
        .available_runtime_models()
        .into_iter()
        .map(|model| {
            let size_bytes = (model.size_mib.max(0.0) * 1024.0 * 1024.0) as u64;
            let backend = model.backend.as_deref().unwrap_or("llama");
            json!({
                "name": model.id,
                "model": model.id,
                "size": size_bytes,
                "details": {
                    "format": backend,
                    "family": backend,
                },
                "capabilities": model.capabilities,
                "purpose": model.purpose,
                "primary": model.id == primary_id,
            })
        })
        .collect::<Vec<_>>();
    Json(json!({ "models": models })).into_response()
}

async fn ollama_ps_endpoint(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let status = state.supervisor.status();
    let mut running = Vec::new();
    if let Some(active_id) = status.active_gpu_model.as_deref()
        && let Some(model) = state.supervisor.find_runtime_model(active_id)
    {
        let size_bytes = (model.size_mib.max(0.0) * 1024.0 * 1024.0) as u64;
        let backend = model.backend.as_deref().unwrap_or("llama");
        running.push(json!({
            "name": model.id,
            "model": model.id,
            "size": size_bytes,
            "size_vram": size_bytes,
            "details": {
                "format": backend,
                "family": backend,
            }
        }));
    }
    Json(json!({ "models": running })).into_response()
}

async fn ollama_show_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let requested = request
        .get("model")
        .or_else(|| request.get("name"))
        .and_then(Value::as_str);
    let model = match resolve_requested_model(&state.supervisor, requested) {
        Ok(model) => model,
        Err((status, msg)) => {
            return api_error(status, "invalid_request_error", "model_not_found", msg);
        }
    };
    let backend = model.backend.as_deref().unwrap_or("llama");
    Json(json!({
        "model": model.id,
        "backend": backend,
        "capabilities": model.capabilities,
        "purpose": model.purpose,
        "recommended_ctx": model.recommended_ctx,
        "details": {
            "format": backend,
            "family": backend,
        }
    }))
    .into_response()
}

fn ollama_messages_to_openai(messages: &[Value]) -> Result<Vec<Value>> {
    let mut converted = Vec::with_capacity(messages.len());
    for msg in messages {
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .context("Each message must include a string 'role'")?;
        let text = msg.get("content").and_then(Value::as_str).unwrap_or("");
        if let Some(images) = msg.get("images").and_then(Value::as_array)
            && !images.is_empty()
        {
            let mut parts = vec![json!({"type": "text", "text": text})];
            for img in images {
                let raw = img
                    .as_str()
                    .context("Ollama message 'images' entries must be base64 strings")?;
                let parsed = decode_image_value(&json!(raw))?;
                parts.push(json!({
                    "type": "image_url",
                    "image_url": {
                        "url": format!("data:{};base64,{}", parsed.mime_type, parsed.base64)
                    }
                }));
            }
            converted.push(json!({"role": role, "content": parts}));
        } else if let Some(content) = msg.get("content") {
            converted.push(json!({"role": role, "content": content}));
        } else {
            converted.push(json!({"role": role, "content": ""}));
        }
    }
    Ok(converted)
}

async fn ollama_chat_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let Some(raw_messages) = request.get("messages").and_then(Value::as_array) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_messages",
            "'messages' must be a non-empty array",
        );
    };
    let openai_messages = match ollama_messages_to_openai(raw_messages) {
        Ok(msgs) => msgs,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_messages",
                err.to_string(),
            );
        }
    };
    run_ollama_completion(state, &request, openai_messages, false).await
}

async fn ollama_generate_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let prompt = request
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or("");
    let system = request
        .get("system")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mut messages = Vec::new();
    if let Some(sys) = system {
        messages.push(json!({"role": "system", "content": sys}));
    }
    let mut user_msg = json!({"role": "user", "content": prompt});
    if let Some(images) = request.get("images") {
        user_msg["images"] = images.clone();
    }
    let converted = match ollama_messages_to_openai(&[user_msg]) {
        Ok(msgs) => msgs,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_images",
                err.to_string(),
            );
        }
    };
    messages.extend(converted);
    run_ollama_completion(state, &request, messages, true).await
}

async fn run_ollama_completion(
    state: ApiState,
    request: &Value,
    messages: Vec<Value>,
    is_generate: bool,
) -> Response {
    let stream = request
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut openai_req = json!({
        "messages": messages,
        "stream": stream,
    });
    if let Some(model) = request.get("model") {
        openai_req["model"] = model.clone();
    }
    if let Some(think) = request.get("think") {
        openai_req["think"] = think.clone();
    }
    if let Some(concise) = request.get("concise") {
        openai_req["concise"] = concise.clone();
    }
    if let Some(tools) = request.get("tools") {
        openai_req["tools"] = tools.clone();
    }
    if let Some(tc) = request.get("tool_choice") {
        openai_req["tool_choice"] = tc.clone();
    }
    if let Some(fmt) = request.get("format") {
        if fmt.is_string() {
            openai_req["response_format"] = json!({"type": "json_object"});
        } else if fmt.is_object() {
            openai_req["response_format"] = json!({"type": "json_schema", "json_schema": fmt});
        }
    }
    if let Some(opts) = request.get("options").and_then(Value::as_object) {
        if let Some(temp) = opts.get("temperature") {
            openai_req["temperature"] = temp.clone();
        }
        if let Some(num_predict) = opts.get("num_predict") {
            openai_req["max_tokens"] = num_predict.clone();
        }
        for (src_key, dst_key) in [
            ("top_p", "top_p"),
            ("top_k", "top_k"),
            ("min_p", "min_p"),
            ("repeat_penalty", "repeat_penalty"),
            ("seed", "seed"),
            ("stop", "stop"),
        ] {
            if let Some(val) = opts.get(src_key) {
                openai_req[dst_key] = val.clone();
            }
        }
    }
    if let Some(temp) = request.get("temperature") {
        openai_req["temperature"] = temp.clone();
    }
    if let Some(max_tokens) = request.get("max_tokens") {
        openai_req["max_tokens"] = max_tokens.clone();
    }

    let explicit_named_model = request
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|m| !m.is_empty() && !matches!(m, "default" | "primary"));
    let (model_id, mut payload) = match prepare_openai_chat_payload(&state.supervisor, openai_req) {
        Ok(parsed) => parsed,
        Err(resp) => return resp,
    };
    if let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "_aieco_source".to_string(),
            json!(if is_generate {
                "API /api/generate"
            } else {
                "API /api/chat"
            }),
        );
    }
    let was_stream = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if explicit_named_model {
        state.supervisor.activate_request_primary(&model_id);
    }

    match state
        .supervisor
        .openai_chat_completions(&model_id, payload)
        .await
    {
        Ok(OpenAiChatResponse::Json(body)) => {
            let content = body
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or("");
            let thinking = body
                .pointer("/choices/0/message/reasoning_content")
                .and_then(Value::as_str);
            let done_reason = body
                .pointer("/choices/0/finish_reason")
                .and_then(Value::as_str)
                .unwrap_or("stop");
            let prompt_tokens = body
                .pointer("/usage/prompt_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let eval_tokens = body
                .pointer("/usage/completion_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let created_at = chrono::Utc::now().to_rfc3339();
            let mut out = if is_generate {
                json!({
                    "model": model_id,
                    "created_at": created_at,
                    "response": content,
                    "done": true,
                    "done_reason": done_reason,
                    "prompt_eval_count": prompt_tokens,
                    "eval_count": eval_tokens,
                })
            } else {
                let mut msg = json!({"role": "assistant", "content": content});
                if let Some(t) = thinking
                    && !t.is_empty()
                {
                    msg["thinking"] = json!(t);
                }
                json!({
                    "model": model_id,
                    "created_at": created_at,
                    "message": msg,
                    "done": true,
                    "done_reason": done_reason,
                    "prompt_eval_count": prompt_tokens,
                    "eval_count": eval_tokens,
                })
            };
            if is_generate
                && let Some(t) = thinking
                && !t.is_empty()
            {
                out["thinking"] = json!(t);
            }
            if let Some(chain) = body.get("aieco_delegation_chain") {
                out["aieco_delegation_chain"] = chain.clone();
            }
            if was_stream {
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/x-ndjson")
                    .body(Body::from(format!("{out}\n")))
                    .unwrap_or_else(|err| {
                        api_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "server_error",
                            "stream_init_failed",
                            err.to_string(),
                        )
                    })
            } else {
                (StatusCode::OK, Json(out)).into_response()
            }
        }
        Ok(OpenAiChatResponse::UpstreamError { status, body }) => {
            let code = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST);
            (code, Json(body)).into_response()
        }
        Ok(OpenAiChatResponse::SseChannel { rx: mut sse_rx, lease }) => {
            let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(16);
            let stream_model = model_id.clone();
            tokio::spawn(async move {
                let _lease = lease;
                let mut sse_buf = String::new();
                let mut sent_done = false;
                while let Some(item) = sse_rx.recv().await {
                    match item {
                        Ok(bytes) => {
                            if !process_sse_chunk_for_ollama(
                                &bytes,
                                &mut sse_buf,
                                &stream_model,
                                is_generate,
                                &tx,
                                &mut sent_done,
                            )
                            .await
                            {
                                return;
                            }
                            if sent_done {
                                break;
                            }
                        }
                        Err(err) => {
                            let _ = tx.send(Err(err)).await;
                            return;
                        }
                    }
                }
                if !sent_done {
                    send_ollama_done(&stream_model, is_generate, &tx).await;
                }
            });
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8")
                .header(header::CACHE_CONTROL, "no-cache")
                .body(Body::from_stream(ChannelByteStream { rx }))
                .unwrap_or_else(|err| {
                    api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "stream_init_failed",
                        err.to_string(),
                    )
                })
        }
        Ok(OpenAiChatResponse::Stream { mut response, lease }) => {
            let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(16);
            let stream_model = model_id.clone();
            tokio::spawn(async move {
                let _lease = lease;
                let mut sse_buf = String::new();
                let mut sent_done = false;
                loop {
                    tokio::select! {
                        _ = tx.closed() => break,
                        chunk = response.chunk() => {
                            match chunk {
                                Ok(Some(bytes)) => {
                                    if !process_sse_chunk_for_ollama(
                                        &bytes,
                                        &mut sse_buf,
                                        &stream_model,
                                        is_generate,
                                        &tx,
                                        &mut sent_done,
                                    )
                                    .await
                                    {
                                        return;
                                    }
                                    if sent_done {
                                        break;
                                    }
                                }
                                Ok(None) => {
                                    if !sent_done {
                                        send_ollama_done(&stream_model, is_generate, &tx).await;
                                    }
                                    break;
                                }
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
                .header(header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8")
                .header(header::CACHE_CONTROL, "no-cache")
                .body(Body::from_stream(ChannelByteStream { rx }))
                .unwrap_or_else(|err| {
                    api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "stream_init_failed",
                        err.to_string(),
                    )
                })
        }
        Err(err) => api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "inference_failed",
            err.to_string(),
        ),
    }
}

async fn ollama_embed_endpoint(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if !authorized(&headers, &state.token) {
        return unauthorized_response();
    }
    let inputs = match parse_text_inputs(&request) {
        Ok(inputs) => inputs,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_input",
                err.to_string(),
            );
        }
    };
    let requested_model = request.get("model").and_then(Value::as_str);
    let model = match resolve_capability_model(&state.supervisor, requested_model, "embeddings") {
        Ok(model) => model,
        Err(resp) => return resp,
    };
    let emb_opts = match parse_embedding_options(&request) {
        Ok(opts) => opts,
        Err(err) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_embedding_options",
                err.to_string(),
            );
        }
    };
    match state
        .supervisor
        .embed_texts_with_flow(&model.id, &inputs, &emb_opts, "API /api/embed", None)
        .await
    {
        Ok(mut result) => {
            if let Some(first) = result
                .get("embeddings")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .cloned()
                && let Some(obj) = result.as_object_mut()
            {
                obj.insert("embedding".to_string(), first);
            }
            (StatusCode::OK, Json(result)).into_response()
        }
        Err(err) => api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "embedding_failed",
            err.to_string(),
        ),
    }
}

// ---------------------------------------------------------------------------
// Shared Request Parsers & Helpers
// ---------------------------------------------------------------------------

struct ImageInput {
    mime_type: String,
    base64: String,
}

fn sniff_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("image/jpeg")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn decode_image_value(value: &Value) -> Result<ImageInput> {
    let (explicit_mime, supplied) = if let Some(s) = value.as_str() {
        (None, s)
    } else {
        let mime = value
            .get("mime_type")
            .and_then(Value::as_str)
            .context("image.mime_type is required")?;
        if !matches!(mime, "image/png" | "image/jpeg" | "image/webp") {
            bail!("Unsupported image type '{mime}'. Use PNG, JPEG, or WebP.");
        }
        let data = value
            .get("data")
            .and_then(Value::as_str)
            .context("image.data must contain base64 image bytes")?;
        (Some(mime), data)
    };
    let (actual_mime, encoded) = if let Some(data_url) = supplied.strip_prefix("data:") {
        let (header, data) = data_url.split_once(',').context("Invalid image data URL")?;
        let url_mime = header
            .strip_suffix(";base64")
            .context("Image data URL must use base64 encoding")?;
        (Some(url_mime), data)
    } else {
        (explicit_mime, supplied)
    };
    if let (Some(exp), Some(act)) = (explicit_mime, actual_mime)
        && exp != act
    {
        bail!("image.mime_type does not match the data URL type");
    }
    if encoded.len() > 12_000_000 {
        bail!("Encoded image exceeds the 8 MiB image limit");
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded.trim())
        .context("image data is not valid standard base64")?;
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        bail!("Image must contain between 1 byte and 8 MiB of data");
    }
    let resolved_mime = actual_mime
        .or_else(|| sniff_image_mime(&bytes))
        .unwrap_or("image/png");
    if !matches!(resolved_mime, "image/png" | "image/jpeg" | "image/webp") {
        bail!("Unsupported image type '{resolved_mime}'. Use PNG, JPEG, or WebP.");
    }
    Ok(ImageInput {
        mime_type: resolved_mime.to_string(),
        base64: base64::engine::general_purpose::STANDARD.encode(bytes),
    })
}

fn parse_image(args: &Value) -> Result<ImageInput> {
    let image = args
        .get("image")
        .or_else(|| {
            args.get("images")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
        })
        .context("This endpoint requires an 'image' field (object or base64/data-URL string)")?;
    decode_image_value(image)
}

fn parse_image_generation_options(request: &Value) -> Result<ImageGenerationOptions> {
    let mut ref_images_base64 = Vec::new();
    if let Some(arr) = request.get("ref_images").and_then(Value::as_array) {
        for item in arr {
            ref_images_base64.push(decode_image_value(item)?.base64);
        }
    }
    if let Some(single) = request
        .get("ref_image")
        .or_else(|| request.get("image"))
        .filter(|v| !v.is_null())
    {
        ref_images_base64.push(decode_image_value(single)?.base64);
    }
    let init_image_base64 = match request.get("init_image").filter(|v| !v.is_null()) {
        Some(v) => Some(decode_image_value(v)?.base64),
        None => None,
    };
    let mask_image_base64 = match request
        .get("mask_image")
        .or_else(|| request.get("mask"))
        .filter(|v| !v.is_null())
    {
        Some(v) => Some(decode_image_value(v)?.base64),
        None => None,
    };
    let control_image_base64 = match request.get("control_image").filter(|v| !v.is_null()) {
        Some(v) => Some(decode_image_value(v)?.base64),
        None => None,
    };
    let strength = match request.get("strength").filter(|v| !v.is_null()) {
        Some(v) => {
            let val = v.as_f64().context("'strength' must be a number")? as f32;
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                bail!("'strength' must be between 0.0 and 1.0");
            }
            Some(val)
        }
        None => None,
    };
    let control_strength = match request.get("control_strength").filter(|v| !v.is_null()) {
        Some(v) => {
            let val = v.as_f64().context("'control_strength' must be a number")? as f32;
            if !val.is_finite() || !(0.0..=2.0).contains(&val) {
                bail!("'control_strength' must be between 0.0 and 2.0");
            }
            Some(val)
        }
        None => None,
    };
    let steps = request
        .get("steps")
        .and_then(Value::as_u64)
        .map(|v| (v as u32).clamp(1, 100));
    let cfg_scale = request
        .get("cfg_scale")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .map(|v| v as f32);
    let guidance = request
        .get("guidance")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .map(|v| v as f32);
    let sampling_method = request
        .get("sampling_method")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let scheduler = request
        .get("scheduler")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let vae_tiling = request.get("vae_tiling").and_then(Value::as_bool);
    let control_type = request
        .get("control_type")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let control_net_path = request
        .get("control_net_path")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let seed = request.get("seed").and_then(Value::as_i64);
    let negative_prompt = request
        .get("negative_prompt")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let loras = parse_lora_list_value(request.get("loras"))?;
    Ok(ImageGenerationOptions {
        ref_images_base64,
        init_image_base64,
        strength,
        steps,
        cfg_scale,
        guidance,
        sampling_method,
        scheduler,
        vae_tiling,
        seed,
        negative_prompt,
        mask_image_base64,
        control_image_base64,
        control_strength,
        control_type,
        control_net_path,
        loras,
    })
}

fn parse_embedding_options(request: &Value) -> Result<EmbeddingOptions> {
    let dimensions = match request.get("dimensions").filter(|v| !v.is_null()) {
        Some(v) => {
            let d = v.as_u64().context("'dimensions' must be a positive integer")? as usize;
            if d == 0 {
                bail!("'dimensions' must be >= 1");
            }
            Some(d)
        }
        None => None,
    };
    let task_type = request
        .get("task_type")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    Ok(EmbeddingOptions {
        dimensions,
        task_type,
    })
}

fn parse_onnx_options(request: &Value, point: Option<(f32, f32)>) -> OnnxTaskOptions {
    OnnxTaskOptions {
        point,
        cellprob_threshold: request
            .get("cellprob_threshold")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .map(|v| v as f32),
        flow_threshold: request
            .get("flow_threshold")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .map(|v| v as f32),
        min_size: request
            .get("min_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize),
        include_flows: request
            .get("include_flows")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        include_patches: request
            .get("include_patches")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        image_size: request
            .get("image_size")
            .and_then(Value::as_u64)
            .map(|v| v as u32),
    }
}

fn request_mentions_8k(args: &Value) -> bool {
    let text = args
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_lowercase();
    text.contains("8k") || text.contains("7680")
}

fn encode_upscale_preview(png_bytes: &[u8], max_bytes: usize) -> Option<(&'static str, Vec<u8>)> {
    if png_bytes.len() <= max_bytes {
        return Some(("image/png", png_bytes.to_vec()));
    }
    let img = image::load_from_memory(png_bytes).ok()?;
    let mut buf = std::io::Cursor::new(Vec::new());
    if img.write_to(&mut buf, image::ImageFormat::Jpeg).is_ok()
        && buf.get_ref().len() <= max_bytes
    {
        return Some(("image/jpeg", buf.into_inner()));
    }
    let resized = img.resize(2048, 2048, image::imageops::FilterType::Lanczos3);
    let mut preview = std::io::Cursor::new(Vec::new());
    resized
        .write_to(&mut preview, image::ImageFormat::Jpeg)
        .ok()?;
    (preview.get_ref().len() <= max_bytes).then(|| ("image/jpeg", preview.into_inner()))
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

fn parse_generation_size(args: &Value) -> Result<(u32, u32)> {
    if let Some(size) = args.get("size").and_then(Value::as_str) {
        let (w_str, h_str) = size
            .trim()
            .split_once('x')
            .or_else(|| size.trim().split_once('X'))
            .context("'size' must be formatted like '1024x1024'")?;
        let w: u32 = w_str.trim().parse().context("Invalid width in 'size'")?;
        let h: u32 = h_str.trim().parse().context("Invalid height in 'size'")?;
        validate_dim(w)?;
        validate_dim(h)?;
        return Ok((w, h));
    }
    let width = dimension(args, "width", 1024)?;
    let height = dimension(args, "height", 1024)?;
    Ok((width, height))
}

fn validate_dim(value: u32) -> Result<()> {
    if !(128..=2048).contains(&value) || value % 64 != 0 {
        bail!("Image dimensions must be from 128 to 2048 and divisible by 64");
    }
    Ok(())
}

fn dimension(args: &Value, key: &str, default: u32) -> Result<u32> {
    let Some(value) = args.get(key) else {
        return Ok(default);
    };
    let value = value
        .as_u64()
        .context("Image dimensions must be integers")?;
    let value = u32::try_from(value).context("Image dimension is too large")?;
    validate_dim(value)?;
    Ok(value)
}

fn parse_point(args: &Value) -> Result<Option<(f32, f32)>> {
    let Some(point) = args.get("point").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let (x, y) = if let Some(arr) = point.as_array() {
        if arr.len() != 2 {
            bail!("point array must contain [x, y]");
        }
        (
            arr[0].as_f64().context("point[0] must be numeric")?,
            arr[1].as_f64().context("point[1] must be numeric")?,
        )
    } else {
        (
            point
                .get("x")
                .and_then(Value::as_f64)
                .context("point.x must be between 0 and 1")?,
            point
                .get("y")
                .and_then(Value::as_f64)
                .context("point.y must be between 0 and 1")?,
        )
    };
    if !x.is_finite() || !y.is_finite() || !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
        bail!("Segmentation point x and y values must be normalized from 0 to 1");
    }
    Ok(Some((x as f32, y as f32)))
}

async fn send_ollama_done(
    stream_model: &str,
    is_generate: bool,
    tx: &mpsc::Sender<std::result::Result<Bytes, std::io::Error>>,
) {
    let done_obj = if is_generate {
        json!({
            "model": stream_model,
            "created_at": chrono::Utc::now().to_rfc3339(),
            "response": "",
            "done": true,
            "done_reason": "stop",
        })
    } else {
        json!({
            "model": stream_model,
            "created_at": chrono::Utc::now().to_rfc3339(),
            "message": {"role": "assistant", "content": ""},
            "done": true,
            "done_reason": "stop",
        })
    };
    let _ = tx.send(Ok(Bytes::from(format!("{done_obj}\n")))).await;
}

async fn process_sse_chunk_for_ollama(
    bytes: &Bytes,
    sse_buf: &mut String,
    stream_model: &str,
    is_generate: bool,
    tx: &mpsc::Sender<std::result::Result<Bytes, std::io::Error>>,
    sent_done: &mut bool,
) -> bool {
    sse_buf.push_str(&String::from_utf8_lossy(bytes));
    while let Some(pos) = sse_buf.find('\n') {
        let line = sse_buf[..pos].trim().to_string();
        sse_buf.drain(..=pos);
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            send_ollama_done(stream_model, is_generate, tx).await;
            *sent_done = true;
            return true;
        }
        if let Ok(ev) = serde_json::from_str::<Value>(data) {
            let delta_text = ev
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
                .unwrap_or("");
            let delta_thinking = ev
                .pointer("/choices/0/delta/reasoning_content")
                .and_then(Value::as_str)
                .unwrap_or("");
            if delta_text.is_empty() && delta_thinking.is_empty() {
                continue;
            }
            let chunk_obj = if is_generate {
                let mut obj = json!({
                    "model": stream_model,
                    "created_at": chrono::Utc::now().to_rfc3339(),
                    "response": delta_text,
                    "done": false,
                });
                if !delta_thinking.is_empty() {
                    obj["thinking"] = json!(delta_thinking);
                }
                obj
            } else {
                let mut msg = json!({"role": "assistant", "content": delta_text});
                if !delta_thinking.is_empty() {
                    msg["thinking"] = json!(delta_thinking);
                }
                json!({
                    "model": stream_model,
                    "created_at": chrono::Utc::now().to_rfc3339(),
                    "message": msg,
                    "done": false,
                })
            };
            if tx.send(Ok(Bytes::from(format!("{chunk_obj}\n")))).await.is_err() {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineConfig;
    use crate::runtime::test_support::{TempRoot, dummy_hardware};

    #[tokio::test]
    async fn api_endpoints_respect_auth_and_remove_mcp() {
        let root = TempRoot::new("api-ep");
        root.touch("runtimes/llama.cpp/llama-b13171/llama-server");
        root.touch("runtimes/stable-diffusion.cpp/sd-cli");
        root.touch("models/primary.gguf");
        root.touch("models/disabled.gguf");
        root.touch("models/4x-UltraSharp.pth");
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

[[models]]
id = "ultrasharp_upscale"
backend = "stable_diffusion"
path = "models/4x-UltraSharp.pth"
capabilities = ["upscale"]
"#,
        );
        let config = EngineConfig::default();
        let supervisor =
            ModelSupervisor::load(root.path.clone(), &config, dummy_hardware()).unwrap();
        let token = "test-token-012345678901234567890123456789";
        let state = ApiState {
            supervisor,
            token: Arc::from(token),
            output_dir: root.path.join("data"),
            api_config: config.api.clone(),
        };

        // Ensure /mcp route is completely gone (404 Not Found).
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_state = state.clone();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(server_state)).await;
        });
        let http = reqwest::Client::new();
        let mcp_resp = http
            .post(format!("http://{addr}/mcp"))
            .bearer_auth(token)
            .json(&json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}))
            .send()
            .await
            .unwrap();
        assert_eq!(mcp_resp.status(), StatusCode::NOT_FOUND);
        server_task.abort();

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
        let mut ids = models_json["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["id"].as_str())
            .collect::<Vec<_>>();
        ids.sort();
        assert_eq!(ids, vec!["only_primary", "ultrasharp_upscale"]);

        let tags_resp = ollama_tags_endpoint(State(state.clone()), headers.clone()).await;
        assert_eq!(tags_resp.status(), StatusCode::OK);
        let tags_bytes = axum::body::to_bytes(tags_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let tags_json: Value = serde_json::from_slice(&tags_bytes).unwrap();
        let tag_names = tags_json["models"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["name"].as_str())
            .collect::<Vec<_>>();
        assert_eq!(tag_names, vec!["only_primary", "ultrasharp_upscale"]);

        let version_resp = ollama_version_endpoint(State(state.clone()), headers.clone()).await;
        assert_eq!(version_resp.status(), StatusCode::OK);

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
        assert_eq!(
            resolve_thinking_and_concise(&state.supervisor, &json!({"think": false})),
            (true, false)
        );

        let ps_unauth = live_ps_endpoint(State(state.clone()), HeaderMap::new()).await;
        assert_eq!(ps_unauth.status(), StatusCode::UNAUTHORIZED);

        let ps_ok = live_ps_endpoint(State(state.clone()), headers.clone()).await;
        assert_eq!(ps_ok.status(), StatusCode::OK);

        let ollama_ps = ollama_ps_endpoint(State(state.clone()), headers.clone()).await;
        assert_eq!(ollama_ps.status(), StatusCode::OK);

        let soul_unauth = soul_get_endpoint(State(state.clone()), HeaderMap::new()).await;
        assert_eq!(soul_unauth.status(), StatusCode::UNAUTHORIZED);
        let soul_ok = soul_get_endpoint(State(state.clone()), headers.clone()).await;
        assert_eq!(soul_ok.status(), StatusCode::OK);
        let soul_set = soul_set_endpoint(
            State(state.clone()),
            headers.clone(),
            Json(json!({"soul_md": "# Soul\nUnified test soul."})),
        )
        .await;
        assert_eq!(soul_set.status(), StatusCode::OK);
        let soul_mem = soul_remember_endpoint(
            State(state.clone()),
            headers.clone(),
            Json(json!({"kind": "preference", "note": "Keep answers concise"})),
        )
        .await;
        assert_eq!(soul_mem.status(), StatusCode::OK);
        assert_eq!(state.supervisor.soul_memories().len(), 1);
        let soul_clear = soul_clear_memory_endpoint(State(state.clone()), headers.clone()).await;
        assert_eq!(soul_clear.status(), StatusCode::OK);
        assert!(state.supervisor.soul_memories().is_empty());

        let logs_unauth =
            logs_get_endpoint(State(state.clone()), HeaderMap::new(), Query(LogsQuery { lines: None }))
                .await;
        assert_eq!(logs_unauth.status(), StatusCode::UNAUTHORIZED);
        let logs_ok =
            logs_get_endpoint(State(state.clone()), headers.clone(), Query(LogsQuery { lines: Some(25) }))
                .await;
        assert_eq!(logs_ok.status(), StatusCode::OK);
        let logs_lvl = logs_config_endpoint(
            State(state.clone()),
            headers.clone(),
            Json(json!({"level": 5, "enabled": true, "persist": false})),
        )
        .await;
        assert_eq!(logs_lvl.status(), StatusCode::OK);
        assert_eq!(state.supervisor.log_config().level.level_num(), 5);
        assert!(state.supervisor.is_log_loaded());
        let logs_off = logs_config_endpoint(
            State(state.clone()),
            headers.clone(),
            Json(json!({"enabled": false, "persist": false})),
        )
        .await;
        assert_eq!(logs_off.status(), StatusCode::OK);
        assert!(!state.supervisor.is_log_loaded());
        let logs_clear = logs_clear_endpoint(State(state.clone()), headers).await;
        assert_eq!(logs_clear.status(), StatusCode::OK);

        assert!(request_mentions_8k(&json!({"prompt": "Make it 8K please"})));
        assert!(!request_mentions_8k(&json!({"prompt": "Upscale 4x"})));
        assert_eq!(
            parse_generation_size(&json!({"size": "512x768"})).unwrap(),
            (512, 768)
        );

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
