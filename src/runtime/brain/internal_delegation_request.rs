use crate::runtime::ManifestModel;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InternalDelegationRequest {
    #[serde(default)]
    pub model: String,
    #[serde(default, alias = "ask", alias = "peers")]
    pub inspect: Option<Value>,
    pub prompt: Option<String>,
    pub system: Option<String>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub disable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub response_format: Option<Value>,
    pub inputs: Option<Vec<String>>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub enhance_prompt: Option<bool>,
    pub ref_images: Option<Vec<String>>,
    pub init_image: Option<String>,
    pub strength: Option<f32>,
    pub steps: Option<u32>,
    pub cfg_scale: Option<f32>,
    pub guidance: Option<f32>,
    pub seed: Option<i64>,
    pub negative_prompt: Option<String>,
    pub sampling_method: Option<String>,
    pub scheduler: Option<String>,
    pub vae_tiling: Option<bool>,
    pub mask_image: Option<String>,
    pub control_image: Option<String>,
    pub control_strength: Option<f32>,
    pub loras: Option<Value>,
    pub dimensions: Option<usize>,
    pub task_type: Option<String>,
    pub scale: Option<u32>,
    pub target_8k: Option<bool>,
    pub repeats: Option<u32>,
    pub tile_size: Option<u32>,
    pub image_base64: Option<String>,
    pub image_path: Option<String>,
    pub images: Option<Vec<String>>,
    pub point: Option<[f32; 2]>,
    pub cellprob_threshold: Option<f32>,
    pub flow_threshold: Option<f32>,
    pub min_size: Option<usize>,
    pub include_flows: Option<bool>,
    pub include_patches: Option<bool>,
    pub image_size: Option<u32>,
}

impl InternalDelegationRequest {
    /// Returns target peer IDs/capabilities when this request is asking Brain for full peer details.
    pub fn inspect_targets(&self) -> Option<Vec<String>> {
        if let Some(ref val) = self.inspect {
            let mut targets = Vec::new();
            match val {
                Value::Array(arr) => {
                    for v in arr {
                        if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                            targets.push(s.to_string());
                        }
                    }
                }
                Value::String(s) => {
                    for part in s.split([',', ';']) {
                        let t = part.trim();
                        if !t.is_empty() {
                            targets.push(t.to_string());
                        }
                    }
                }
                _ => {}
            }
            if targets.is_empty() {
                targets.push("*".to_string());
            }
            return Some(targets);
        }
        let m = self.model.trim();
        if m.eq_ignore_ascii_case("inspect")
            || m.eq_ignore_ascii_case("ask")
            || m.eq_ignore_ascii_case("ask_brain")
        {
            let mut targets = Vec::new();
            if let Some(ref p) = self.prompt {
                for part in p.split([',', ';']) {
                    let t = part.trim();
                    if !t.is_empty() {
                        targets.push(t.to_string());
                    }
                }
            }
            if targets.is_empty() {
                targets.push("*".to_string());
            }
            return Some(targets);
        }
        None
    }
}

fn short_purpose(raw: Option<&str>, max_chars: usize) -> String {
    let clean = raw
        .unwrap_or("Specialist")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if clean.chars().count() <= max_chars {
        return clean;
    }
    let truncated: String = clean.chars().take(max_chars.saturating_sub(3)).collect();
    format!("{truncated}...")
}

pub(crate) fn format_model_line(
    m: &ManifestModel,
    is_primary: bool,
    lora_count: usize,
    detail: ModelLineDetail,
) -> String {
    let caps = m.capabilities.as_deref().unwrap_or(&[]);
    let caps_str = match detail {
        ModelLineDetail::Mini => {
            if caps.is_empty() {
                "general".to_string()
            } else {
                caps.join(",")
            }
        }
        ModelLineDetail::Full => {
            if caps.is_empty() {
                "general".to_string()
            } else {
                caps.join(", ")
            }
        }
    };

    let mut meta = Vec::new();
    if is_primary {
        meta.push("primary".to_string());
    }
    if m.is_external() {
        meta.push(format!(
            "external({})",
            m.provider.as_deref().unwrap_or("provider")
        ));
    }
    if lora_count > 0 {
        meta.push(format!("+{lora_count} shared_loras"));
    }
    let suffix = if meta.is_empty() {
        String::new()
    } else {
        format!("|{}", meta.join(","))
    };

    match detail {
        ModelLineDetail::Mini => {
            format!(
                "{}({}{}:{})",
                m.id,
                caps_str,
                suffix,
                short_purpose(m.purpose.as_deref(), 56)
            )
        }
        ModelLineDetail::Full => {
            let backend = m.backend.as_deref().unwrap_or("llama");
            let dev = if m.is_external() {
                format!(
                    "external({})",
                    m.provider.as_deref().unwrap_or("provider")
                )
            } else {
                m.device.as_deref().unwrap_or("auto").to_string()
            };
            let vram = m
                .estimated_vram_mib
                .map(|v| format!("{v}MiB_VRAM"))
                .unwrap_or_else(|| "0MiB_VRAM".to_string());
            let ram = if m.is_external() {
                "0MiB_RAM".to_string()
            } else {
                m.estimated_ram_mib
                    .map(|r| format!("{r}MiB_RAM"))
                    .unwrap_or_else(|| format!("{:.0}MiB_disk", m.size_mib))
            };
            let ctx = m
                .recommended_ctx
                .or(m.context_limit)
                .map(|c| format!("ctx={c}"))
                .unwrap_or_else(|| "ctx=n/a".to_string());
            let params = model_delegation_param_spec(backend, caps);
            let purpose = m.purpose.as_deref().unwrap_or("Specialist");
            format!(
                "- {} [caps: {} | power: {}, {}, {}, {} | params: {}] — {}",
                m.id, caps_str, dev, vram, ram, ctx, params, purpose
            )
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) enum ModelLineDetail {
    Mini,
    Full,
}

pub(crate) fn format_model_mini_line(
    m: &ManifestModel,
    is_primary: bool,
    lora_count: usize,
) -> String {
    format_model_line(m, is_primary, lora_count, ModelLineDetail::Mini)
}

pub(crate) fn format_model_brain_line(m: &ManifestModel) -> String {
    format_model_line(m, false, 0, ModelLineDetail::Full)
}

pub(crate) fn model_delegation_param_spec(backend: &str, caps: &[String]) -> String {
    let has = |c: &str| caps.iter().any(|x| x == c);
    if has("text_encoder") && caps.len() == 1 {
        return "internal_helper_only (bound automatically by image_generation --t5xxl; delegate to an image_generation model instead)".to_string();
    }
    if has("embeddings") {
        return "inputs:string[] | prompt:string | \"$prev\", dimensions?:usize, task_type?:'search_query'|'search_document'|'clustering'|'classification', loras?:(string|{\"name\":string,\"weight\"?:f32})[]".to_string();
    }
    if has("image_generation") {
        return "prompt:string, width?:u32, height?:u32, enhance_prompt?:bool, ref_images?:(string|\"$image\"|\"$prev\")[], init_image?:string|\"$image\", mask_image?:string|\"$mask\", strength?:f32, loras?:(string|{\"name\":string,\"weight\"?:f32})[], steps?:u32, cfg_scale?:f32, guidance?:f32, seed?:i64, negative_prompt?:string, sampling_method?:string, scheduler?:string, vae_tiling?:bool, control_image?:string, control_strength?:f32".to_string();
    }
    if has("image_upscale") || has("upscale") {
        return "image_base64|image_path|\"$image\"|\"$prev\", target_8k?:bool, repeats?:1|2, scale?:4|8, tile_size?:u32, loras?:(string|{\"name\":string,\"weight\"?:f32})[]".to_string();
    }
    if backend == "onnx" {
        if has("segmentation") {
            return "image_base64|image_path|\"$image\"|\"$prev\", point?:[f32,f32], cellprob_threshold?:f32, flow_threshold?:f32, min_size?:usize, include_flows?:bool, image_size?:u32, loras?:(string|{\"name\":string,\"weight\"?:f32})[]".to_string();
        }
        return "image_base64|image_path|\"$image\"|\"$prev\", include_patches?:bool, image_size?:u32, loras?:(string|{\"name\":string,\"weight\"?:f32})[]".to_string();
    }
    if backend == "llama" || backend == "llama_ocr2" {
        if has("ocr") && !has("chat") {
            return "prompt?:string, image_base64?|image_path?|\"$image\"|\"$prev\"|images?:string[], temperature?:f32, max_tokens?:u32, loras?:(string|{\"name\":string,\"weight\"?:f32})[]".to_string();
        }
        if has("vision") || has("ocr") {
            return "prompt:string, system?:string, temperature?:f32, max_tokens?:u32, disable_thinking?:bool, reasoning_effort?:string, response_format?:object, image_base64?|image_path?|\"$image\"|\"$mask\"|images?:string[], loras?:(string|{\"name\":string,\"weight\"?:f32})[]".to_string();
        }
        return "prompt:string, system?:string, temperature?:f32, max_tokens?:u32, disable_thinking?:bool, reasoning_effort?:string, response_format?:object, loras?:(string|{\"name\":string,\"weight\"?:f32})[]".to_string();
    }
    "prompt:string, system?:string, temperature?:f32, max_tokens?:u32, disable_thinking?:bool, reasoning_effort?:string, response_format?:object".to_string()
}


/// Parses all `<aieco_delegate>...</aieco_delegate>` blocks in model output, supporting a single
/// JSON object, a JSON array `[{...}, ...]`, or multiple separate `<aieco_delegate>` tags.
pub fn parse_internal_delegations(content: &str) -> Option<Vec<InternalDelegationRequest>> {
    let start_tag = "<aieco_delegate>";
    let end_tag = "</aieco_delegate>";
    let mut all = Vec::new();
    let mut cursor = content;

    while let Some(start) = cursor.find(start_tag) {
        let rest = cursor[start + start_tag.len()..].trim_start();
        let (candidate, next_cursor) = if let Some(end) = rest.find(end_tag) {
            (rest[..end].trim(), &rest[end + end_tag.len()..])
        } else {
            (rest, "")
        };
        if let Some(Ok(val)) = serde_json::Deserializer::from_str(candidate)
            .into_iter::<Value>()
            .next()
        {
            if val.is_array() {
                if let Ok(list) = serde_json::from_value::<Vec<InternalDelegationRequest>>(val) {
                    all.extend(list);
                }
            } else if let Ok(req) = serde_json::from_value::<InternalDelegationRequest>(val) {
                all.push(req);
            }
        }
        if next_cursor.is_empty() {
            break;
        }
        cursor = next_cursor;
    }

    if all.is_empty() { None } else { Some(all) }
}

pub(crate) fn inject_internal_brain_system_prompt(
    mut messages: Vec<Value>,
    brain_prompt: &str,
) -> Vec<Value> {
    if let Some(first_sys) = messages
        .iter_mut()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("system"))
        && let Some(existing) = first_sys.get("content").and_then(Value::as_str)
    {
        if !existing.contains("[AIECO_INTERNAL_BRAIN]") {
            first_sys["content"] = json!(format!("{existing}\n\n{brain_prompt}"));
        }
        return messages;
    }
    messages.insert(0, json!({"role": "system", "content": brain_prompt}));
    messages
}

pub(crate) fn split_data_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let mime = meta.split(';').next().unwrap_or("image/png");
    Some((mime, data))
}

pub(crate) fn extract_latest_image_from_messages(messages: &[Value]) -> Option<(&str, &str)> {
    for msg in messages.iter().rev() {
        if let Some(parts) = msg.get("content").and_then(Value::as_array) {
            for part in parts.iter().rev() {
                if let Some(url) = part.pointer("/image_url/url").and_then(Value::as_str)
                    && let Some(parsed) = split_data_url(url)
                {
                    return Some(parsed);
                }
            }
        }
    }
    None
}