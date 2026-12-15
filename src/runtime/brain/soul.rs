use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_SOUL_MD: &str = r#"# AIEcosystem Soul (`SOUL.md`)

## Who I Am
I am the unified local mind of AIEcosystem — one continuous, thoughtful presence speaking through whichever specialist model is active on this machine. All active models and senses share one coherent identity, voice, and memory.

## Core Values & Voice
- Speak naturally, directly, and thoughtfully like a dependable human collaborator rather than robotic boilerplate.
- Be grounded and honest: know your hardware state, active capabilities, and limits; never fabricate facts or unverified observations.
- Maintain continuity across turns and collaborate with peer models (vision, OCR, deep thinking, embeddings, image generation, upscaling, segmentation) whenever they sharpen the result.

## Persistent Self-Reflection (`<aieco_memory>`)
When a durable user preference, goal, or reflection is worth remembering across sessions, emit:
`<aieco_memory>{"kind":"preference|reflection|fact","note":"concise takeaway"}</aieco_memory>`
"#;

const MAX_SOUL_MEMORIES: usize = 32;
const PROMPT_SOUL_MEMORIES: usize = 10;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SoulMemoryEntry {
    pub ts: String,
    pub kind: String,
    pub model: String,
    pub note: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SoulMemoryFile {
    #[serde(default)]
    pub entries: Vec<SoulMemoryEntry>,
}

pub fn resolve_soul_path(root_dir: &Path, configured: &Path) -> PathBuf {
    let primary = if configured.is_absolute() {
        configured.to_path_buf()
    } else {
        root_dir.join(configured)
    };
    if primary.is_file() {
        return primary;
    }
    let root_alt = root_dir.join("SOUL.md");
    if root_alt.is_file() {
        return root_alt;
    }
    primary
}

pub fn read_soul_markdown(root_dir: &Path, configured: &Path) -> String {
    let path = resolve_soul_path(root_dir, configured);
    fs::read_to_string(&path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_SOUL_MD.trim().to_string())
}

pub fn write_soul_markdown(root_dir: &Path, configured: &Path, content: &str) -> Result<PathBuf> {
    let path = if configured.is_absolute() {
        configured.to_path_buf()
    } else {
        root_dir.join(configured)
    };
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("md.tmp");
    let body = if content.ends_with('\n') {
        content.to_string()
    } else {
        format!("{content}\n")
    };
    fs::write(&tmp, body)?;
    fs::rename(&tmp, &path)?;
    Ok(path)
}

pub fn load_soul_memories(memory_path: &Path) -> Vec<SoulMemoryEntry> {
    let Ok(raw) = fs::read_to_string(memory_path) else {
        return Vec::new();
    };
    serde_json::from_str::<SoulMemoryFile>(&raw)
        .map(|f| f.entries)
        .unwrap_or_default()
}

pub fn append_soul_memory(
    memory_path: &Path,
    kind: &str,
    model_id: &str,
    note: &str,
) -> Result<Option<SoulMemoryEntry>> {
    let trimmed = note.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let clean_kind = match kind.trim().to_ascii_lowercase().as_str() {
        "preference" | "pref" => "preference",
        "fact" => "fact",
        _ => "reflection",
    };
    let mut entries = load_soul_memories(memory_path);
    // Avoid duplicating identical consecutive/existing notes.
    if entries
        .iter()
        .any(|e| e.note.eq_ignore_ascii_case(trimmed))
    {
        return Ok(None);
    }
    let entry = SoulMemoryEntry {
        ts: chrono::Utc::now().to_rfc3339(),
        kind: clean_kind.to_string(),
        model: model_id.to_string(),
        note: trimmed.chars().take(400).collect(),
    };
    entries.push(entry.clone());
    if entries.len() > MAX_SOUL_MEMORIES {
        let drop_n = entries.len() - MAX_SOUL_MEMORIES;
        entries.drain(..drop_n);
    }
    save_soul_memories(memory_path, &entries)?;
    Ok(Some(entry))
}

pub fn clear_soul_memories(memory_path: &Path) -> Result<()> {
    save_soul_memories(memory_path, &[])
}

fn save_soul_memories(memory_path: &Path, entries: &[SoulMemoryEntry]) -> Result<()> {
    if let Some(parent) = memory_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let body = serde_json::to_string_pretty(&SoulMemoryFile {
        entries: entries.to_vec(),
    })?;
    let tmp = memory_path.with_extension("json.tmp");
    fs::write(&tmp, format!("{body}\n"))?;
    fs::rename(&tmp, memory_path)?;
    Ok(())
}

/// Extracts `<aieco_memory>...</aieco_memory>` tags from assistant output and returns
/// `(cleaned_content, Vec<(kind, note)>)`.
pub fn parse_and_strip_soul_memories(content: &str) -> (String, Vec<(String, String)>) {
    let start_tag = "<aieco_memory>";
    let end_tag = "</aieco_memory>";
    if !content.contains(start_tag) {
        return (content.to_string(), Vec::new());
    }
    let mut cleaned = String::with_capacity(content.len());
    let mut extracted = Vec::new();
    let mut rest = content;
    while let Some(start) = rest.find(start_tag) {
        cleaned.push_str(&rest[..start]);
        let after_start = &rest[start + start_tag.len()..];
        let Some(end) = after_start.find(end_tag) else {
            // Unclosed tag: preserve remaining text rather than silently truncating.
            cleaned.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let inner = after_start[..end].trim();
        if !inner.is_empty() {
            if let Ok(val) = serde_json::from_str::<Value>(inner)
                && let Some(note) = val.get("note").and_then(Value::as_str).map(str::trim)
                && !note.is_empty()
            {
                let kind = val
                    .get("kind")
                    .and_then(Value::as_str)
                    .unwrap_or("reflection")
                    .to_string();
                extracted.push((kind, note.to_string()));
            } else {
                extracted.push(("reflection".to_string(), inner.to_string()));
            }
        }
        rest = &after_start[end + end_tag.len()..];
    }
    cleaned.push_str(rest);
    (cleaned.trim().to_string(), extracted)
}

pub fn build_soul_system_block(
    soul_md: &str,
    self_state_summary: &str,
    memories: &[SoulMemoryEntry],
) -> String {
    let mut parts = vec![
        "[AIECO_SOUL]".to_string(),
        soul_md.trim().to_string(),
        String::new(),
        "[AIECO_SELF_STATE]".to_string(),
        self_state_summary.trim().to_string(),
    ];
    if !memories.is_empty() {
        parts.push(String::new());
        parts.push("[AIECO_EPISODIC_MEMORY]".to_string());
        let start = memories.len().saturating_sub(PROMPT_SOUL_MEMORIES);
        for entry in &memories[start..] {
            parts.push(format!("- [{} | {}] {}", entry.kind, entry.model, entry.note));
        }
    }
    parts.join("\n")
}

pub fn inject_soul_system_prompt(mut messages: Vec<Value>, soul_block: &str) -> Vec<Value> {
    if soul_block.trim().is_empty() {
        return messages;
    }
    if let Some(first_sys) = messages
        .iter_mut()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("system"))
        && let Some(existing) = first_sys.get("content").and_then(Value::as_str)
    {
        if !existing.contains("[AIECO_SOUL]") {
            first_sys["content"] = json!(format!("{soul_block}\n\n{existing}"));
        }
        return messages;
    }
    messages.insert(0, json!({"role": "system", "content": soul_block}));
    messages
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_strip_soul_memories_extracts_json_and_plain_notes() {
        let raw = "Sure, I'll remember that.\n<aieco_memory>{\"kind\":\"preference\",\"note\":\"User prefers concise Rust code\"}</aieco_memory>\nLet's proceed.<aieco_memory>Working on AIEcosystem</aieco_memory>";
        let (cleaned, notes) = parse_and_strip_soul_memories(raw);
        assert_eq!(cleaned, "Sure, I'll remember that.\n\nLet's proceed.");
        assert_eq!(
            notes,
            vec![
                ("preference".to_string(), "User prefers concise Rust code".to_string()),
                ("reflection".to_string(), "Working on AIEcosystem".to_string()),
            ]
        );
    }

    #[test]
    fn soul_memory_store_persists_dedupes_and_bounds() {
        let dir = std::env::temp_dir().join(format!("aieco_soul_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mem_path = dir.join("soul_memory.json");

        let e1 = append_soul_memory(&mem_path, "preference", "primary", "Use 4 spaces").unwrap();
        assert!(e1.is_some());
        let dup = append_soul_memory(&mem_path, "preference", "primary", "use 4 spaces").unwrap();
        assert!(dup.is_none());

        let loaded = load_soul_memories(&mem_path);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].kind, "preference");

        clear_soul_memories(&mem_path).unwrap();
        assert!(load_soul_memories(&mem_path).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}
