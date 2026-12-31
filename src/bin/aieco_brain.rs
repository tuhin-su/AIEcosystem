use aiecosystem::config::{EngineConfig, resolve_engine_home};
use aiecosystem::hardware::HardwareProfile;
use aiecosystem::logging;
use aiecosystem::runtime::{
    parse_lora_list_value, EmbeddingOptions, ImageGenerationOptions, ModelSupervisor,
    OnnxTaskOptions, OpenAiChatResponse,
};
use aiecosystem::security;
use anyhow::Result;
use base64::Engine;
use clap::Parser;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;

#[derive(Parser)]
#[command(name = "aieco-brain", version, about = "AIEcosystem standalone Brain core runtime")]
struct BrainCli {
    #[arg(long)]
    home: Option<PathBuf>,
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    no_model_boot: bool,
    #[arg(long)]
    hardware_update: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    security::enforce_master_runtime_identity()?;

    let cli = BrainCli::parse();
    let home = resolve_engine_home(cli.home.as_deref());
    let config_path = match cli.config {
        Some(p) if p.is_absolute() => p,
        Some(p) => home.join(p),
        None => home.join("config/config.json"),
    };
    let mut config = EngineConfig::load_or_init(&config_path)?;
    config.resolve_paths(&home);
    let _ = logging::init_process_logging(&config.log, true)?;
    if !config.brain.enabled {
        tracing::warn!("brain.enabled is false in {}; aieco-brain exiting cleanly.", config_path.display());
        return Ok(());
    }
    config.ensure_dirs()?;
    let hardware = HardwareProfile::load_or_probe(&config.hardware_profile_path, cli.hardware_update)?;
    let supervisor = ModelSupervisor::load(home, &config, hardware)?;
    supervisor.set_config_path(&config_path);

    if !cli.no_model_boot && supervisor.always_load_when_idle {
        let gaming = supervisor.poll_lifecycle_tick();
        if !gaming.active
            && let Err(err) = supervisor.ensure_gpu_model(&supervisor.primary_model_id())
        {
            tracing::warn!("Primary model will load on demand: {err}");
        }
    }

    let sock_path = config.data_dir.join("brain.sock");
    if sock_path.exists() {
        let _ = std::fs::remove_file(&sock_path);
    }
    let listener = UnixListener::bind(&sock_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600));
    }

    let ipc_sup = Arc::clone(&supervisor);
    let ipc_cfg_path = config_path.clone();
    let ipc_task = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let sup = Arc::clone(&ipc_sup);
            let cfg_p = ipc_cfg_path.clone();
            tokio::spawn(async move {
                let (reader, mut writer) = stream.into_split();
                let mut lines = BufReader::new(reader).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Ok(req) = serde_json::from_str::<Value>(&line) {
                        let act = req.get("action").and_then(Value::as_str);
                        if act == Some("debug_stream") {
                            let mut rx = sup.subscribe_debug();
                            let mut ticker = tokio::time::interval(Duration::from_secs(1));
                            loop {
                                tokio::select! {
                                    _ = ticker.tick() => {
                                        let msg = json!({"event": "tick", "data": sup.live_debug_tick_snapshot()});
                                        if writer.write_all(format!("{msg}\n").as_bytes()).await.is_err() {
                                            break;
                                        }
                                    }
                                    ev = rx.recv() => {
                                        if let Ok(ev) = ev {
                                            let msg = json!({"event": "trace", "data": ev});
                                            if writer.write_all(format!("{msg}\n").as_bytes()).await.is_err() {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        let wants_stream = act == Some("chat")
                            && (req.get("stream").and_then(Value::as_bool) == Some(true)
                                || req
                                    .pointer("/payload/stream")
                                    .and_then(Value::as_bool)
                                    == Some(true));
                        if wants_stream {
                            handle_ipc_chat_stream(&sup, &req, &mut writer).await;
                            continue;
                        }
                    }
                    let resp = handle_ipc_line(&sup, &cfg_p, &line).await;
                    let _ = writer.write_all(format!("{resp}\n").as_bytes()).await;
                }
            });
        }
    });

    let poll_secs = supervisor
        .manifest
        .lifecycle
        .as_ref()
        .and_then(|l| l.gaming_poll_interval_secs)
        .unwrap_or(3)
        .max(1);
    let mut tick = tokio::time::interval(Duration::from_secs(poll_secs));
    tracing::info!(
        "aieco-brain started (standalone mode, Unix IPC at {}, HTTP API not loaded).",
        sock_path.display()
    );

    loop {
        tokio::select! {
            _ = shutdown_signal() => break,
            _ = tick.tick() => { supervisor.poll_lifecycle_tick(); }
        }
    }
    ipc_task.abort();
    let _ = std::fs::remove_file(&sock_path);
    supervisor.shutdown_all();
    Ok(())
}

async fn handle_ipc_line(sup: &Arc<ModelSupervisor>, cfg_path: &PathBuf, line: &str) -> Value {
    let Ok(req) = serde_json::from_str::<Value>(line) else {
        return json!({"ok": false, "error": "invalid_json"});
    };
    match req.get("action").and_then(Value::as_str).unwrap_or("") {
        "ps" => json!({"ok": true, "ps": sup.live_ps_snapshot()}),
        "topology" => json!({"ok": true, "topology": sup.brain_topology_json()}),
        "loras" => json!({"ok": true, "loras": sup.all_available_loras_json()}),
        "recall" => {
            let query = req
                .get("query")
                .or_else(|| req.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("*")
                .to_string();
            let caller = req
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("");
            let result = sup.recall_knowledge(caller, &[query], None);
            json!({"ok": true, "recall": result})
        }
        "import_lora" => {
            let Some(source) = req
                .get("source")
                .or_else(|| req.get("path"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return json!({"ok": false, "error": "import_lora requires 'source' path"});
            };
            let id = req.get("id").and_then(Value::as_str);
            let purpose = req.get("purpose").and_then(Value::as_str);
            let force = req.get("force").and_then(Value::as_bool).unwrap_or(false);
            match aiecosystem::model_package::import_lora_file(
                &sup.root_dir,
                cfg_path,
                std::path::Path::new(source),
                id,
                purpose,
                force,
            ) {
                Ok(lora) => {
                    let _ = sup.reload_brain_config(cfg_path);
                    json!({"ok": true, "lora": lora})
                }
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            }
        }
        "minmap" => match aiecosystem::hf_minmap::minmap_status_json(&sup.root_dir, cfg_path) {
            Ok(minmap) => json!({"ok": true, "minmap": minmap}),
            Err(err) => json!({"ok": false, "error": err.to_string()}),
        },
        "pull" | "download" => {
            let Some(target) = req
                .get("target")
                .or_else(|| req.get("model"))
                .or_else(|| req.get("repo"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return json!({"ok": false, "error": "pull requires 'target' (minmap alias or HF repo)"});
            };
            let norm_target = target.to_ascii_lowercase();
            if matches!(
                norm_target.as_str(),
                "default" | "defaults" | "all-default" | "all_default" | "all-loras" | "all_loras"
            ) {
                let force = req.get("force").and_then(Value::as_bool).unwrap_or(false);
                return match aiecosystem::hf_minmap::pull_batch_from_minmap(
                    &sup.root_dir,
                    cfg_path,
                    &norm_target,
                    force,
                )
                .await
                {
                    Ok(results) => {
                        let _ = sup.reload_brain_config(cfg_path);
                        json!({"ok": true, "results": results, "result": results.first()})
                    }
                    Err(err) => json!({"ok": false, "error": err.to_string()}),
                };
            }
            let capabilities = req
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
            let opts = aiecosystem::hf_minmap::HfPullOptions {
                target: target.to_string(),
                file: req.get("file").and_then(Value::as_str).map(str::to_string),
                id: req.get("id").and_then(Value::as_str).map(str::to_string),
                kind: req.get("kind").and_then(Value::as_str).map(str::to_string),
                quant: req.get("quant").and_then(Value::as_str).map(str::to_string),
                purpose: req.get("purpose").and_then(Value::as_str).map(str::to_string),
                capabilities,
                ctx: req.get("ctx").and_then(Value::as_u64).map(|v| v as u32),
                gpu_layers: req.get("gpu_layers").and_then(Value::as_i64).map(|v| v as i32),
                primary: req.get("primary").and_then(Value::as_bool).unwrap_or(false),
                force: req.get("force").and_then(Value::as_bool).unwrap_or(false),
            };
            match aiecosystem::hf_minmap::pull_from_minmap_or_hf(&sup.root_dir, cfg_path, opts).await
            {
                Ok(result) => {
                    let _ = sup.reload_brain_config(cfg_path);
                    json!({"ok": true, "result": result})
                }
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            }
        }
        "soul_get" => json!({"ok": true, "soul": sup.soul_snapshot_json()}),
        "soul_set" => {
            let Some(content) = req
                .get("soul_md")
                .or_else(|| req.get("content"))
                .and_then(Value::as_str)
            else {
                return json!({"ok": false, "error": "'soul_md' string is required"});
            };
            match sup.write_soul(content) {
                Ok(_) => json!({"ok": true, "soul": sup.soul_snapshot_json()}),
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            }
        }
        "soul_remember" => {
            let note = req
                .get("note")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if note.is_empty() {
                return json!({"ok": false, "error": "'note' must be a non-empty string"});
            }
            let kind = req
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("reflection");
            let model = req
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| sup.primary_model_id());
            match sup.remember_soul_note(kind, &model, note) {
                Ok(entry) => json!({
                    "ok": true,
                    "added": entry.is_some(),
                    "entry": entry,
                    "memories": sup.soul_memories(),
                }),
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            }
        }
        "soul_clear" => match sup.clear_soul_memory() {
            Ok(()) => json!({"ok": true, "cleared": true, "memories": sup.soul_memories()}),
            Err(err) => json!({"ok": false, "error": err.to_string()}),
        },
        "logs_get" => {
            let max_lines = req.get("lines").and_then(Value::as_u64).unwrap_or(100) as usize;
            match sup.log_snapshot_json(max_lines) {
                Ok(logs) => json!({"ok": true, "logs": logs}),
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            }
        }
        "logs_config" => match sup.update_log_settings(cfg_path, &req) {
            Ok(logs) => json!({"ok": true, "logs": logs}),
            Err(err) => json!({"ok": false, "error": err.to_string()}),
        },
        "logs_clear" => match sup.clear_logs() {
            Ok(()) => json!({"ok": true, "cleared": true}),
            Err(err) => json!({"ok": false, "error": err.to_string()}),
        },
        "reload" => match sup.reload_brain_config(cfg_path) {
            Ok(brain) => json!({"ok": true, "brain": brain}),
            Err(err) => json!({"ok": false, "error": err.to_string()}),
        },
        "ocr" => {
            let model_id = match requested_model_id(&req) {
                Some(id) => id.to_string(),
                None => match sup.default_model_for_capability("ocr") {
                    Ok(id) => id,
                    Err(err) => return json!({"ok": false, "error": err.to_string()}),
                },
            };
            let prompt = req
                .get("prompt")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("OCR:");
            let mut img_list = Vec::new();
            if let Some(arr) = req.get("images").and_then(Value::as_array) {
                for v in arr {
                    if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        img_list.push(s.to_string());
                    }
                }
            }
            if img_list.is_empty()
                && let Some(s) = req.get("image").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
            {
                img_list.push(s.to_string());
            }
            if img_list.is_empty() {
                return json!({"ok": false, "error": "ocr requires base64 'image' or 'images'"});
            }
            let mut parts = Vec::with_capacity(img_list.len() + 1);
            for raw in img_list {
                let url = if raw.starts_with("data:") {
                    raw
                } else {
                    format!("data:image/png;base64,{raw}")
                };
                parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
            }
            parts.push(json!({"type": "text", "text": prompt}));
            let mut payload = json!({
                "model": model_id,
                "messages": [{"role": "user", "content": parts}],
                "stream": false,
                "soul": false,
                "internal_brain": false,
                "top_p": req.get("top_p").cloned().unwrap_or_else(|| json!(1.0)),
                "min_p": req.get("min_p").cloned().unwrap_or_else(|| json!(0.0)),
                "repeat_penalty": req.get("repeat_penalty").cloned().unwrap_or_else(|| json!(1.0)),
                "_aieco_source": "IPC ocr",
            });
            for k in ["temperature", "max_tokens", "soul", "internal_brain"] {
                if let Some(v) = req.get(k) {
                    payload[k] = v.clone();
                }
            }
            match sup.openai_chat_completions(&model_id, payload).await {
                Ok(OpenAiChatResponse::Json(body)) => json!({"ok": true, "response": body}),
                Ok(OpenAiChatResponse::UpstreamError { status, body }) => {
                    json!({"ok": false, "status": status, "error": body})
                }
                Ok(_) => json!({"ok": false, "error": "unexpected_stream_for_ocr"}),
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            }
        }
        "chat" => {
            let mut payload = req.get("payload").cloned().unwrap_or_else(|| req.clone());
            let requested = req
                .get("model")
                .or_else(|| payload.get("model"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let explicit_named = requested.is_some_and(|m| !matches!(m, "default" | "primary"));
            let model_id = match requested {
                None | Some("default") | Some("primary") => sup.primary_model_id(),
                Some(id) => id.to_string(),
            };
            let Some(model) = sup.find_available_runtime_model(&model_id) else {
                return json!({"ok": false, "error": sup.explain_unavailable_model(&model_id)});
            };
            let promote_primary = payload
                .as_object_mut()
                .and_then(|obj| obj.remove("promote_primary"))
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| {
                    payload.get("internal_brain").and_then(Value::as_bool) != Some(false)
                });
            if explicit_named && promote_primary {
                sup.activate_request_primary(&model_id);
            }
            if let Some(obj) = payload.as_object_mut() {
                obj.remove("action");
                obj.insert("model".to_string(), json!(model_id));
                obj.insert("_aieco_source".to_string(), json!("IPC chat"));
            }
            sup.normalize_chat_controls(&model, &mut payload);
            match sup.openai_chat_completions(&model_id, payload).await {
                Ok(OpenAiChatResponse::Json(body)) => json!({"ok": true, "response": body}),
                Ok(OpenAiChatResponse::UpstreamError { status, body }) => {
                    json!({"ok": false, "status": status, "error": body})
                }
                Ok(OpenAiChatResponse::Stream { .. } | OpenAiChatResponse::SseChannel { .. }) => {
                    json!({"ok": false, "error": "streaming_not_supported_over_line_ipc"})
                }
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            }
        }
        "embed" => {
            let model_id = match requested_model_id(&req) {
                Some(id) => id.to_string(),
                None => match sup.default_model_for_capability("embeddings") {
                    Ok(id) => id,
                    Err(err) => return json!({"ok": false, "error": err.to_string()}),
                },
            };
            let inputs: Vec<String> = req
                .get("inputs")
                .or_else(|| req.get("input"))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .or_else(|| {
                    req.get("input")
                        .and_then(Value::as_str)
                        .map(|s| vec![s.to_string()])
                })
                .unwrap_or_default();
            if inputs.is_empty() {
                return json!({"ok": false, "error": "embed requires 'input' or 'inputs'"});
            }
            let emb_opts = EmbeddingOptions {
                dimensions: req
                    .get("dimensions")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
                    .filter(|&v| v > 0),
                task_type: req
                    .get("task_type")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
            };
            match sup
                .embed_texts_with_flow(&model_id, &inputs, &emb_opts, "IPC embed", None)
                .await {
                Ok(res) => json!({"ok": true, "response": res}),
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            }
        }
        "generate_image" => {
            let model_id = match requested_model_id(&req) {
                Some(id) => id.to_string(),
                None => match sup.default_model_for_capability("image_generation") {
                    Ok(id) => id,
                    Err(err) => return json!({"ok": false, "error": err.to_string()}),
                },
            };
            let Some(prompt) = req
                .get("prompt")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return json!({"ok": false, "error": "generate_image requires 'prompt'"});
            };
            let width = req.get("width").and_then(Value::as_u64).unwrap_or(512) as u32;
            let height = req.get("height").and_then(Value::as_u64).unwrap_or(512) as u32;
            let mut ref_images_base64 = Vec::new();
            if let Some(arr) = req.get("ref_images").and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        ref_images_base64.push(s.to_string());
                    }
                }
            }
            if let Some(single) = req
                .get("ref_image")
                .or_else(|| req.get("image"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                ref_images_base64.push(single.to_string());
            }
            let init_image_base64 = req
                .get("init_image")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let strength = req
                .get("strength")
                .and_then(Value::as_f64)
                .map(|v| (v as f32).clamp(0.0, 1.0));
            let mask_image_base64 = req
                .get("mask_image")
                .or_else(|| req.get("mask"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let control_image_base64 = req
                .get("control_image")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let loras = match parse_lora_list_value(req.get("loras")) {
                Ok(v) => v,
                Err(err) => return json!({"ok": false, "error": err.to_string()}),
            };
            let opts = ImageGenerationOptions {
                ref_images_base64,
                init_image_base64,
                strength,
                steps: req
                    .get("steps")
                    .and_then(Value::as_u64)
                    .map(|v| (v as u32).clamp(1, 100)),
                cfg_scale: req
                    .get("cfg_scale")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .map(|v| v as f32),
                guidance: req
                    .get("guidance")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .map(|v| v as f32),
                sampling_method: req
                    .get("sampling_method")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                scheduler: req
                    .get("scheduler")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                vae_tiling: req.get("vae_tiling").and_then(Value::as_bool),
                seed: req.get("seed").and_then(Value::as_i64),
                negative_prompt: req
                    .get("negative_prompt")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                mask_image_base64,
                control_image_base64,
                control_strength: req
                    .get("control_strength")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .map(|v| (v as f32).clamp(0.0, 2.0)),
                control_type: req
                    .get("control_type")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                control_net_path: req
                    .get("control_net_path")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                loras,
            };
            let enhance = req
                .get("enhance_prompt")
                .and_then(Value::as_bool)
                .unwrap_or_else(|| {
                    opts.ref_images_base64.is_empty() && opts.init_image_base64.is_none()
                });
            let out_dir = sup.media_output_dir("generated");
            match sup
                .generate_image_with_flow(
                    &model_id,
                    prompt,
                    enhance,
                    width,
                    height,
                    &out_dir,
                    &opts,
                    "IPC generate_image",
                    None,
                )
                .await
            {
                Ok(res) => {
                    let persisted = res.output_path.is_some();
                    let b64_json = if !persisted || res.bytes.len() <= 32 * 1024 * 1024 {
                        Some(base64::engine::general_purpose::STANDARD.encode(&res.bytes))
                    } else {
                        None
                    };
                    json!({
                        "ok": true,
                        "model": model_id,
                        "output_path": res.output_path,
                        "b64_json": b64_json,
                        "bytes": res.bytes.len(),
                        "stored_in": if persisted { "disk" } else { "ram" },
                        "persisted_to_disk": persisted,
                        "model_chain": res.model_chain,
                    })
                }
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            }
        }
        "upscale" => {
            let model_id = match requested_model_id(&req) {
                Some(id) => id.to_string(),
                None => match sup.default_model_for_capability("upscale") {
                    Ok(id) => id,
                    Err(err) => return json!({"ok": false, "error": err.to_string()}),
                },
            };
            let Some(image_b64) = req.get("image").and_then(Value::as_str) else {
                return json!({"ok": false, "error": "upscale requires base64 'image'"});
            };
            let target_8k = req.get("target_8k").and_then(Value::as_bool).unwrap_or(false);
            let repeats = req.get("repeats").and_then(Value::as_u64).unwrap_or(1) as u32;
            let tile_size = req.get("tile_size").and_then(Value::as_u64).unwrap_or(256) as u32;
            let out_dir = sup.media_output_dir("upscaled");
            match sup
                .upscale_image_with_flow(
                    &model_id,
                    image_b64,
                    target_8k,
                    repeats,
                    tile_size,
                    &out_dir,
                    "IPC upscale",
                    None,
                )
                .await
            {
                Ok(res) => {
                    let persisted = res.output_path.is_some();
                    let b64_json = if !persisted || res.bytes.len() <= 32 * 1024 * 1024 {
                        Some(base64::engine::general_purpose::STANDARD.encode(&res.bytes))
                    } else {
                        None
                    };
                    json!({
                        "ok": true,
                        "model": model_id,
                        "output_path": res.output_path,
                        "b64_json": b64_json,
                        "bytes": res.bytes.len(),
                        "stored_in": if persisted { "disk" } else { "ram" },
                        "persisted_to_disk": persisted,
                        "input_size": [res.input_width, res.input_height],
                        "output_size": [res.output_width, res.output_height],
                    })
                }
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            }
        }
        "segment" | "features" => {
            let act = req.get("action").and_then(Value::as_str).unwrap_or("");
            let (cap, task) = if act == "segment" {
                ("segmentation", "segment")
            } else {
                ("visual_features", "features")
            };
            let model_id = match requested_model_id(&req) {
                Some(id) => id.to_string(),
                None => match sup.default_model_for_capability(cap) {
                    Ok(id) => id,
                    Err(err) => return json!({"ok": false, "error": err.to_string()}),
                },
            };
            let Some(image_b64) = req.get("image").and_then(Value::as_str) else {
                return json!({"ok": false, "error": "ONNX task requires base64 'image'"});
            };
            let point = req.get("point").and_then(Value::as_array).and_then(|a| {
                if a.len() == 2 {
                    Some((a[0].as_f64()? as f32, a[1].as_f64()? as f32))
                } else {
                    None
                }
            });
            let onnx_opts = OnnxTaskOptions {
                point,
                cellprob_threshold: req
                    .get("cellprob_threshold")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .map(|v| v as f32),
                flow_threshold: req
                    .get("flow_threshold")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .map(|v| v as f32),
                min_size: req
                    .get("min_size")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize),
                include_flows: req
                    .get("include_flows")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                include_patches: req
                    .get("include_patches")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                image_size: req
                    .get("image_size")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32),
            };
            let src = if act == "segment" {
                "IPC segment"
            } else {
                "IPC features"
            };
            match sup
                .run_onnx_task_with_flow(
                    &model_id,
                    task,
                    "image/png",
                    image_b64,
                    &onnx_opts,
                    src,
                    None,
                )
                .await
            {
                Ok(res) => json!({"ok": true, "response": res}),
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            }
        }
        other => json!({"ok": false, "error": format!("unknown action '{other}'")}),
    }
}

async fn write_sse_bytes_as_ipc_chunks<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    sse_buf: &mut String,
    chunk: &[u8],
) -> bool {
    sse_buf.push_str(&String::from_utf8_lossy(chunk));
    while let Some(pos) = sse_buf.find('\n') {
        let line = sse_buf[..pos].trim_end_matches('\r').trim().to_string();
        sse_buf.drain(..=pos);
        if let Some(data) = line.strip_prefix("data:") {
            let trimmed = data.trim();
            if trimmed == "[DONE]" {
                continue;
            }
            if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                let msg = json!({"ok": true, "event": "chunk", "data": parsed});
                if writer.write_all(format!("{msg}\n").as_bytes()).await.is_err() {
                    return false;
                }
            }
        }
    }
    true
}

async fn handle_ipc_chat_stream<W: tokio::io::AsyncWrite + Unpin>(
    sup: &Arc<ModelSupervisor>,
    req: &Value,
    writer: &mut W,
) {
    let mut payload = req.get("payload").cloned().unwrap_or_else(|| req.clone());
    let requested = req
        .get("model")
        .or_else(|| payload.get("model"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let explicit_named = requested.is_some_and(|m| !matches!(m, "default" | "primary"));
    let model_id = match requested {
        None | Some("default") | Some("primary") => sup.primary_model_id(),
        Some(id) => id.to_string(),
    };
    let Some(model) = sup.find_available_runtime_model(&model_id) else {
        let msg = json!({"ok": false, "error": sup.explain_unavailable_model(&model_id)});
        let _ = writer.write_all(format!("{msg}\n").as_bytes()).await;
        return;
    };
    let promote_primary = payload
        .as_object_mut()
        .and_then(|obj| obj.remove("promote_primary"))
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| {
            payload.get("internal_brain").and_then(Value::as_bool) != Some(false)
        });
    if explicit_named && promote_primary {
        sup.activate_request_primary(&model_id);
    }
    if let Some(obj) = payload.as_object_mut() {
        obj.remove("action");
        obj.insert("model".to_string(), json!(model_id));
        obj.insert("stream".to_string(), json!(true));
        obj.insert("_aieco_source".to_string(), json!("IPC chat (stream)"));
    }
    sup.normalize_chat_controls(&model, &mut payload);
    match sup.openai_chat_completions(&model_id, payload).await {
        Ok(OpenAiChatResponse::Json(body)) => {
            let text = body
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or("");
            let reasoning = body
                .pointer("/choices/0/message/reasoning_content")
                .and_then(Value::as_str)
                .unwrap_or("");
            let tool_calls = body.pointer("/choices/0/message/tool_calls").cloned();
            if !text.is_empty() || !reasoning.is_empty() || tool_calls.is_some() {
                let mut delta = json!({});
                if !reasoning.is_empty() {
                    delta["reasoning_content"] = json!(reasoning);
                }
                if !text.is_empty() {
                    delta["content"] = json!(text);
                }
                if let Some(tcs) = tool_calls {
                    delta["tool_calls"] = tcs;
                }
                let chunk = json!({
                    "ok": true,
                    "event": "chunk",
                    "data": {
                        "id": body.get("id").cloned().unwrap_or_else(|| json!("ipc-stream")),
                        "model": model_id,
                        "choices": [{"index": 0, "delta": delta}]
                    }
                });
                let _ = writer.write_all(format!("{chunk}\n").as_bytes()).await;
            }
            let done = json!({"ok": true, "event": "done", "response": body});
            let _ = writer.write_all(format!("{done}\n").as_bytes()).await;
        }
        Ok(OpenAiChatResponse::Stream { mut response, lease: _lease }) => {
            let mut sse_buf = String::new();
            while let Ok(Some(bytes)) = response.chunk().await {
                if !write_sse_bytes_as_ipc_chunks(writer, &mut sse_buf, &bytes).await {
                    return;
                }
            }
            let done = json!({"ok": true, "event": "done"});
            let _ = writer.write_all(format!("{done}\n").as_bytes()).await;
        }
        Ok(OpenAiChatResponse::SseChannel { mut rx, lease: _lease }) => {
            let mut sse_buf = String::new();
            while let Some(res) = rx.recv().await {
                let Ok(bytes) = res else {
                    break;
                };
                if !write_sse_bytes_as_ipc_chunks(writer, &mut sse_buf, &bytes).await {
                    return;
                }
            }
            let done = json!({"ok": true, "event": "done"});
            let _ = writer.write_all(format!("{done}\n").as_bytes()).await;
        }
        Ok(OpenAiChatResponse::UpstreamError { status, body }) => {
            let err = json!({"ok": false, "status": status, "error": body});
            let _ = writer.write_all(format!("{err}\n").as_bytes()).await;
        }
        Err(err) => {
            let err = json!({"ok": false, "error": err.to_string()});
            let _ = writer.write_all(format!("{err}\n").as_bytes()).await;
        }
    }
}

fn requested_model_id(req: &Value) -> Option<&str> {
    req.get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "default")
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("install SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = sigterm.recv() => {},
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
