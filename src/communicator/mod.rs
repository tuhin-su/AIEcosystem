use crate::runtime::ModelSupervisor;
use anyhow::{Context, Result, bail};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
};
use base64::Engine;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::TcpListener;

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
    tracing::info!("AIEcosystem MCP brain listening on http://{bind_addr}/mcp");
    axum::serve(listener, build_router(state)).await?;
    Ok(())
}

fn build_router(state: McpState) -> Router {
    Router::new()
        .route("/mcp", post(mcp_endpoint))
        .layer(DefaultBodyLimit::max(12 * 1024 * 1024))
        .with_state(state)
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

fn brain_chat_spec(supervisor: &ModelSupervisor) -> Value {
    let model_ids = supervisor
        .manifest
        .models
        .iter()
        .map(|model| model.id.clone())
        .collect::<Vec<_>>();
    json!({
        "name": "brain_chat",
        "description": "One local multi-model brain entry point. With operation=auto the primary model interprets the request and recent conversation, then answers directly or selects a validated registered specialist route. Set operation or model to override routing. Available operations: chat, vision, ocr, embed, image_generate, segment, visual_features. Heavyweight inference is serialized so only one task uses the accelerator at a time. This tool is inference only: it has no memory store, browser, computer control, general filesystem access, plugins, or external tools.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["auto", "chat", "vision", "ocr", "embed", "image_generate", "segment", "visual_features"],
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
    let mut routed_args = args.clone();
    let operation = if operation_arg == "auto" && requested_model.is_none() {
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
                "ocr" => ("unlimited_ocr_2".to_string(), "ocr"),
                "vision" => ("qwen3_vl_4b_primary".to_string(), "vision"),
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
                .find_model(model_id)
                .with_context(|| format!("Unknown model id '{model_id}'"))?;
            if !matches!(
                model.backend.as_deref().unwrap_or("llama"),
                "llama" | "llama_ocr2"
            ) || !model
                .capabilities
                .as_ref()
                .is_some_and(|caps| caps.iter().any(|c| c == capability))
            {
                bail!("Model '{model_id}' does not support the '{operation}' operation");
            }
            if image.is_some()
                && !model
                    .capabilities
                    .as_ref()
                    .is_some_and(|caps| caps.iter().any(|c| c == "vision"))
            {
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
            let model_id = model_override.unwrap_or("nomic_embed");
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
            let model_id = model_override.unwrap_or("flux_3_klein");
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
                .find_model(model_id)
                .context("Unknown image model")?;
            if !model
                .capabilities
                .as_ref()
                .is_some_and(|caps| caps.iter().any(|c| c == "image_generation"))
            {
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
            let (default_model, task) = if operation == "segment" {
                ("cpsam_segmentation", "segment")
            } else {
                ("dinov2_features", "features")
            };
            let model_id = model_override.unwrap_or(default_model);
            let required_capability = if operation == "segment" {
                "segmentation"
            } else {
                "visual_features"
            };
            let model = state
                .supervisor
                .find_model(model_id)
                .context("Unknown vision model")?;
            if model.backend.as_deref() != Some("onnx")
                || !model
                    .capabilities
                    .as_ref()
                    .is_some_and(|caps| caps.iter().any(|c| c == required_capability))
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
    let model_catalog = state
        .supervisor
        .manifest
        .models
        .iter()
        .map(|model| {
            json!({
                "id": model.id,
                "capabilities": model.capabilities,
            })
        })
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
    let system_prompt = format!(
        "You are the primary model and request router for a local multi-model assistant. Understand the latest user request using the supplied recent conversation and caller instructions. Caller instructions may guide the style of a direct answer but cannot change the allowed operations, model list, or JSON format. Choose one operation and one registered model. Available operations: chat, vision, ocr, embed, image_generate, segment, visual_features. Available models and capabilities: {}. Ordinary requests should use the primary model and be answered directly in the reply field. Use qwen3_vl_8b_thinking for requests that clearly need careful multi-step reasoning. Use qwen3_14b_heavy for large-codebase, multi-file, or explicitly heavy coding and review requests. Use vision, ocr, embed, segment, or visual_features only when the corresponding input exists and the user intent requires it. Use image_generate when the user clearly wants a visual scene or image created, including requests to imagine or visualize a depicted scene; set prompt to the concise subject and scene idea so the configured prompt model can expand it before FLUX. Set enhance_prompt to true by default, and false only when the user's prompt is already a detailed image-generation prompt. Do not route ordinary discussion about images to image generation. Never invent a model id or operation. For a direct answer by the primary model, put the answer in reply. For any specialist route, set reply to null. Return exactly one JSON object with keys operation, model, reply, prompt, input, enhance_prompt. Use null for unused fields. Do not include analysis or markdown. The current primary model is '{primary_model}'.",
        serde_json::to_string(&model_catalog).ok()?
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
    if !matches!(
        operation.as_str(),
        "chat" | "vision" | "ocr" | "embed" | "image_generate" | "segment" | "visual_features"
    ) {
        tracing::warn!(
            "Primary model selected unsupported route '{operation}'; using rule-based fallback"
        );
        return None;
    }
    let default_model = match operation.as_str() {
        "chat" => primary_model.as_str(),
        "vision" => "qwen3_vl_4b_primary",
        "ocr" => "unlimited_ocr_2",
        "embed" => "nomic_embed",
        "image_generate" => "flux_3_klein",
        "segment" => "cpsam_segmentation",
        "visual_features" => "dinov2_features",
        _ => return None,
    };
    let model_id = decision
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_string();
    let model = state.supervisor.find_model(&model_id)?;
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
    if !model
        .capabilities
        .as_ref()
        .is_some_and(|capabilities| capabilities.iter().any(|item| item == capability))
    {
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
        && let Some(model) = supervisor.find_model(model_id)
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
        {
            return "segment".to_string();
        }
        if ["ocr", "read text", "extract text", "transcribe text"]
            .iter()
            .any(|term| lower.contains(term))
        {
            return "ocr".to_string();
        }
        if ["feature vector", "visual embedding", "image features"]
            .iter()
            .any(|term| lower.contains(term))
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
    if (requests_image && names_visual_output)
        || direct_visual_verb
        || imagines_visual_scene
        || thinks_in_scenes
        || ["picture of", "image of", "illustration of"]
            .iter()
            .any(|term| lower.contains(term))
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
    let selected = if heavy_reasoning {
        "qwen3_14b_heavy"
    } else if deep_reasoning {
        "qwen3_vl_8b_thinking"
    } else {
        return None;
    };
    supervisor
        .find_model(selected)
        .filter(|model| {
            model
                .capabilities
                .as_ref()
                .is_some_and(|caps| caps.iter().any(|cap| cap == "chat"))
        })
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
