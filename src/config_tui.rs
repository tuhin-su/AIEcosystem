use crate::config::EngineConfig;
use crate::live_ui::{TerminalGuard, terminal_size};
use anyhow::{Result, bail};
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Duration;

pub const CONFIG_BOOL_KEYS: &[(&str, &str)] = &[
    ("brain.enabled", "Master switch for Brain core"),
    ("brain.soul", "Unified SOUL.md persona, self-state & episodic memory"),
    ("brain.internal_brain", "Hard-coupled model-to-model delegation"),
    ("brain.external", "External API model providers (NVIDIA, OpenRouter, Anthropic, Google, ...)"),
    ("brain.chat", "LLM chat / thinking / reasoning module"),
    ("brain.vision", "Multimodal image input (mmproj) module"),
    ("brain.ocr", "OCR document reading (llama_ocr2) module"),
    ("brain.embeddings", "Text embeddings (nomic_embed) RAM module"),
    ("brain.image_generation", "Image generation (FLUX) module"),
    ("brain.upscale", "Image upscaling (ESRGAN) module"),
    ("brain.segmentation", "ONNX segmentation (CPSAM) module"),
    ("brain.visual_features", "ONNX visual features (DINOv2) module"),
    ("api.enabled", "Master switch for HTTP API server"),
    ("api.openai_enabled", "OpenAI-compatible /v1/* endpoints"),
    ("api.ollama_enabled", "Ollama-compatible /api/* endpoints"),
    ("log.enabled", "Enable 5-level file & console logging (not loaded when false)"),
    ("log.console", "Mirror log lines to stderr in server processes"),
    ("storage.save_media_to_disk", "Persist generated/upscaled/mask images to data/ on disk (false = RAM only)"),
    ("single_model_mode", "Restrict runtime to primary model only"),
    ("always_load_when_idle", "Keep primary model loaded when idle"),
    ("disable_thinking", "Suppress <think> blocks by default"),
    ("concise_responses", "Enforce concise direct responses"),
];

pub fn get_config_flag(cfg: &EngineConfig, key: &str) -> Option<bool> {
    match key {
        "brain.enabled" => Some(cfg.brain.enabled),
        "brain.soul" => Some(cfg.brain.soul),
        "brain.internal_brain" => Some(cfg.brain.internal_brain),
        "brain.external" => Some(cfg.brain.external),
        "brain.chat" => Some(cfg.brain.chat),
        "brain.vision" => Some(cfg.brain.vision),
        "brain.ocr" => Some(cfg.brain.ocr),
        "brain.embeddings" => Some(cfg.brain.embeddings),
        "brain.image_generation" => Some(cfg.brain.image_generation),
        "brain.upscale" => Some(cfg.brain.upscale),
        "brain.segmentation" => Some(cfg.brain.segmentation),
        "brain.visual_features" => Some(cfg.brain.visual_features),
        "api.enabled" => Some(cfg.api.enabled),
        "api.openai_enabled" => Some(cfg.api.openai_enabled),
        "api.ollama_enabled" => Some(cfg.api.ollama_enabled),
        "log.enabled" => Some(cfg.log.enabled),
        "log.console" => Some(cfg.log.console),
        "storage.save_media_to_disk" => Some(cfg.storage.save_media_to_disk),
        "single_model_mode" => Some(cfg.single_model_mode),
        "always_load_when_idle" => Some(cfg.always_load_when_idle.unwrap_or(false)),
        "disable_thinking" => Some(cfg.disable_thinking.unwrap_or(false)),
        "concise_responses" => Some(cfg.concise_responses.unwrap_or(false)),
        other if other.starts_with("model:") => {
            let model_id = other.trim_start_matches("model:").trim();
            let not_disabled = !cfg.disabled_models.iter().any(|m| m == model_id);
            let override_enabled = cfg
                .models
                .get(model_id)
                .and_then(|o| o.enabled)
                .unwrap_or(true);
            Some(not_disabled && override_enabled)
        }
        _ => None,
    }
}

pub fn set_config_flag(cfg: &mut EngineConfig, key: &str, value: bool) -> Result<Vec<String>> {
    let mut changed = Vec::new();
    match key {
        "all" => {
            for (k, _) in CONFIG_BOOL_KEYS {
                set_single_flag(cfg, k, value)?;
                changed.push(format!("{k}={value}"));
            }
        }
        "brain.all" => {
            for (k, _) in CONFIG_BOOL_KEYS {
                if k.starts_with("brain.") {
                    set_single_flag(cfg, k, value)?;
                    changed.push(format!("{k}={value}"));
                }
            }
        }
        "api.all" => {
            for (k, _) in CONFIG_BOOL_KEYS {
                if k.starts_with("api.") {
                    set_single_flag(cfg, k, value)?;
                    changed.push(format!("{k}={value}"));
                }
            }
        }
        "log.all" => {
            for (k, _) in CONFIG_BOOL_KEYS {
                if k.starts_with("log.") {
                    set_single_flag(cfg, k, value)?;
                    changed.push(format!("{k}={value}"));
                }
            }
        }
        "storage.all" => {
            for (k, _) in CONFIG_BOOL_KEYS {
                if k.starts_with("storage.") {
                    set_single_flag(cfg, k, value)?;
                    changed.push(format!("{k}={value}"));
                }
            }
        }
        other if other.starts_with("model:") => {
            let model_id = other.trim_start_matches("model:").trim();
            if model_id.is_empty() {
                bail!("Model ID cannot be empty in '{other}'");
            }
            if value {
                cfg.disabled_models.retain(|m| m != model_id);
                if let Some(ov) = cfg.models.get_mut(model_id) {
                    ov.enabled = Some(true);
                }
            } else {
                if !cfg.disabled_models.iter().any(|m| m == model_id) {
                    cfg.disabled_models.push(model_id.to_string());
                }
                if let Some(ov) = cfg.models.get_mut(model_id) {
                    ov.enabled = Some(false);
                }
            }
            changed.push(format!("model:{model_id}={value}"));
        }
        single => {
            set_single_flag(cfg, single, value)?;
            changed.push(format!("{single}={value}"));
        }
    }
    Ok(changed)
}

fn set_single_flag(cfg: &mut EngineConfig, key: &str, value: bool) -> Result<()> {
    match key {
        "brain.enabled" => cfg.brain.enabled = value,
        "brain.soul" => cfg.brain.soul = value,
        "brain.internal_brain" => cfg.brain.internal_brain = value,
        "brain.external" => cfg.brain.external = value,
        "brain.chat" => cfg.brain.chat = value,
        "brain.vision" => cfg.brain.vision = value,
        "brain.ocr" => cfg.brain.ocr = value,
        "brain.embeddings" => cfg.brain.embeddings = value,
        "brain.image_generation" => cfg.brain.image_generation = value,
        "brain.upscale" => cfg.brain.upscale = value,
        "brain.segmentation" => cfg.brain.segmentation = value,
        "brain.visual_features" => cfg.brain.visual_features = value,
        "api.enabled" => cfg.api.enabled = value,
        "api.openai_enabled" => cfg.api.openai_enabled = value,
        "api.ollama_enabled" => cfg.api.ollama_enabled = value,
        "log.enabled" => cfg.log.enabled = value,
        "log.console" => cfg.log.console = value,
        "storage.save_media_to_disk" => cfg.storage.save_media_to_disk = value,
        "single_model_mode" => cfg.single_model_mode = value,
        "always_load_when_idle" => cfg.always_load_when_idle = Some(value),
        "disable_thinking" => cfg.disable_thinking = Some(value),
        "concise_responses" => cfg.concise_responses = Some(value),
        _ => bail!(
            "Unknown config key '{key}'. Valid keys: {}, all, brain.all, api.all, model:<id>",
            CONFIG_BOOL_KEYS
                .iter()
                .map(|(k, _)| *k)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
    Ok(())
}

fn collect_tui_items(cfg: &EngineConfig, config_path: &Path) -> Vec<(String, String)> {
    let mut items: Vec<(String, String)> = CONFIG_BOOL_KEYS
        .iter()
        .map(|(k, d)| ((*k).to_string(), (*d).to_string()))
        .collect();

    let mut model_ids = std::collections::BTreeSet::new();
    let home = config_path
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("."));
    let manifest_path = if cfg.manifest_path.is_absolute() {
        cfg.manifest_path.clone()
    } else {
        home.join(&cfg.manifest_path)
    };
    if let Ok(raw) = std::fs::read_to_string(&manifest_path)
        && let Ok(parsed) = toml::from_str::<toml::Value>(&raw)
        && let Some(models) = parsed.get("models").and_then(toml::Value::as_array)
    {
        for m in models {
            if let Some(id) = m.get("id").and_then(toml::Value::as_str) {
                model_ids.insert(id.to_string());
            }
        }
    }
    for id in cfg.models.keys() {
        model_ids.insert(id.clone());
    }
    for id in model_ids {
        items.push((
            format!("model:{id}"),
            format!("Toggle registered model '{id}'"),
        ));
    }
    items
}

pub fn run_config_tui(config_path: &Path) -> Result<()> {
    let mut cfg = EngineConfig::load_or_init(config_path)?;
    let items = collect_tui_items(&cfg, config_path);
    let _guard = TerminalGuard::enter()?;
    let mut cursor: usize = 0;
    let mut scroll_offset: usize = 0;
    let mut dirty = false;
    let mut status_msg = String::from("Space/Enter: toggle | a: all on | n: all off | s: save | q: quit");
    let mut stdin = io::stdin();
    let mut buf = [0_u8; 16];

    loop {
        let (_cols, rows) = terminal_size();
        let body_rows = rows.saturating_sub(5).max(4);
        if cursor < scroll_offset {
            scroll_offset = cursor;
        } else if cursor >= scroll_offset + body_rows {
            scroll_offset = cursor + 1 - body_rows;
        }
        render_config_tui(
            &cfg,
            &items,
            cursor,
            scroll_offset,
            body_rows,
            dirty,
            &status_msg,
            config_path,
        );
        match stdin.read(&mut buf) {
            Ok(0) => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Ok(n) => {
                let bytes = &buf[..n];
                if bytes == [b'q'] || bytes == [b'Q'] || bytes == [0x03] || bytes == [0x1b] {
                    break;
                }
                if bytes == b"\x1b[A" || bytes == [b'k'] {
                    cursor = cursor.saturating_sub(1);
                } else if bytes == b"\x1b[B" || bytes == [b'j'] {
                    if cursor + 1 < items.len() {
                        cursor += 1;
                    }
                } else if bytes == b"\x1b[5~" {
                    cursor = cursor.saturating_sub(body_rows / 2);
                } else if bytes == b"\x1b[6~" {
                    cursor = (cursor + (body_rows / 2).max(1)).min(items.len().saturating_sub(1));
                } else if bytes == [b' '] || bytes == [b'\r'] || bytes == [b'\n'] {
                    let key = &items[cursor].0;
                    let cur = get_config_flag(&cfg, key).unwrap_or(false);
                    let _ = set_config_flag(&mut cfg, key, !cur);
                    dirty = true;
                    status_msg = format!("Toggled {key} -> {}", !cur);
                } else if bytes == [b'a'] || bytes == [b'A'] {
                    let _ = set_config_flag(&mut cfg, "all", true);
                    dirty = true;
                    status_msg = "Enabled all boolean config switches (unsaved)".to_string();
                } else if bytes == [b'n'] || bytes == [b'N'] {
                    let _ = set_config_flag(&mut cfg, "all", false);
                    dirty = true;
                    status_msg = "Disabled all boolean config switches (unsaved)".to_string();
                } else if bytes == [b's'] || bytes == [b'S'] {
                    cfg.save(config_path)?;
                    dirty = false;
                    status_msg = format!("Saved to {}", config_path.display());
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}

fn render_config_tui(
    cfg: &EngineConfig,
    items: &[(String, String)],
    cursor: usize,
    scroll_offset: usize,
    body_rows: usize,
    dirty: bool,
    status_msg: &str,
    config_path: &Path,
) {
    let (cols, _rows) = terminal_size();
    let w = cols.clamp(72, 110);
    let mut out = String::new();
    out.push_str("\x1b[H\x1b[2J");
    let dirty_badge = if dirty { " \x1b[33m[UNSAVED]\x1b[0m" } else { " \x1b[32m[SAVED]\x1b[0m" };
    out.push_str(&format!(
        "\x1b[1;36mAIEcosystem Config TUI\x1b[0m{dirty_badge}  \x1b[2m[{}/{}] ({})\x1b[0m\n",
        cursor + 1,
        items.len(),
        config_path.display()
    ));
    out.push_str(&format!("\x1b[2m{}\x1b[0m\n", "─".repeat(w)));

    let end = (scroll_offset + body_rows).min(items.len());
    for (idx, (key, desc)) in items.iter().enumerate().take(end).skip(scroll_offset) {
        let val = get_config_flag(cfg, key).unwrap_or(false);
        let pointer = if idx == cursor { "\x1b[1;36m>\x1b[0m" } else { " " };
        let badge = if val {
            "\x1b[1;32m[true ]\x1b[0m"
        } else {
            "\x1b[1;31m[false]\x1b[0m"
        };
        let key_style = if idx == cursor { "\x1b[1m" } else { "" };
        let reset = if idx == cursor { "\x1b[0m" } else { "" };
        out.push_str(&format!(
            "{pointer} {badge} {key_style}{:<28}{reset} \x1b[2m{desc}\x1b[0m\n",
            key
        ));
    }

    out.push_str(&format!("\x1b[2m{}\x1b[0m\n", "─".repeat(w)));
    out.push_str(&format!("\x1b[36m{status_msg}\x1b[0m\n"));
    let mut stdout = io::stdout();
    let _ = stdout.write_all(out.as_bytes());
    let _ = stdout.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_config_flag_toggles_individual_and_bulk_keys() {
        let mut cfg = EngineConfig::default();
        assert_eq!(get_config_flag(&cfg, "brain.ocr"), Some(true));
        set_config_flag(&mut cfg, "brain.ocr", false).unwrap();
        assert_eq!(get_config_flag(&cfg, "brain.ocr"), Some(false));

        set_config_flag(&mut cfg, "api.all", false).unwrap();
        assert!(!cfg.api.enabled && !cfg.api.openai_enabled && !cfg.api.ollama_enabled);

        set_config_flag(&mut cfg, "all", true).unwrap();
        assert!(cfg.api.enabled && cfg.brain.enabled && cfg.single_model_mode);

        set_config_flag(&mut cfg, "model:qwen_image_edit", false).unwrap();
        assert!(cfg.disabled_models.contains(&"qwen_image_edit".to_string()));
        set_config_flag(&mut cfg, "model:qwen_image_edit", true).unwrap();
        assert!(!cfg.disabled_models.contains(&"qwen_image_edit".to_string()));

        assert!(set_config_flag(&mut cfg, "nonexistent.flag", true).is_err());
    }
}
