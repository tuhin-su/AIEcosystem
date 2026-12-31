use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_SOUL_MD: &str = r#"# AIEcosystem Soul
I am **AIEcosystem**, one local mind across all specialist models. Be direct, accurate, and grounded.
Save durable facts/preferences silently: `<aieco_memory>{"kind":"preference|reflection|fact","note":"..."}</aieco_memory>`."#;

const MAX_SOUL_MEMORIES: usize = 128;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SoulMemoryEntry {
    pub ts: String,
    pub kind: String,
    pub model: String,
    pub note: String,
    #[serde(default)]
    pub hits: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_recalled_ts: Option<String>,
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
        hits: 0,
        last_recalled_ts: None,
    };
    entries.push(entry.clone());
    while entries.len() > MAX_SOUL_MEMORIES {
        // Evict the lowest-utility (fewest recalls, oldest) entry rather than blind FIFO.
        if let Some((drop_idx, _)) = entries
            .iter()
            .enumerate()
            .min_by_key(|(idx, e)| (e.hits, *idx))
        {
            entries.remove(drop_idx);
        } else {
            break;
        }
    }
    save_soul_memories(memory_path, &entries)?;
    Ok(Some(entry))
}

pub fn reinforce_soul_memories(memory_path: &Path, matched_notes: &[String]) {
    if matched_notes.is_empty() {
        return;
    }
    let mut entries = load_soul_memories(memory_path);
    if entries.is_empty() {
        return;
    }
    let now = chrono::Utc::now().to_rfc3339();
    let mut changed = false;
    for e in &mut entries {
        if matched_notes.iter().any(|n| n == &e.note) {
            e.hits = e.hits.saturating_add(1);
            e.last_recalled_ts = Some(now.clone());
            changed = true;
        }
    }
    if changed {
        let _ = save_soul_memories(memory_path, &entries);
    }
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
    let mut parts = vec!["[AIECO_SOUL]".to_string(), soul_md.trim().to_string()];
    let state = self_state_summary.trim();
    if !state.is_empty() {
        parts.push("[AIECO_SELF_STATE]".to_string());
        parts.push(state.to_string());
    }
    if !memories.is_empty() {
        parts.push(format!(
            "Memories: {} stored (recall on demand via <aieco_recall>{{\"query\":\"<name_or_topic>\"}}</aieco_recall>).",
            memories.len()
        ));
    }
    parts.push("[/AIECO_SOUL]".to_string());
    parts.join("\n")
}

/// Parses `<aieco_recall>...</aieco_recall>` queries (JSON `{"query":"..."}` / `{"name":"..."}` or plain text).
pub fn parse_recall_requests(content: &str) -> Option<Vec<String>> {
    let start_tag = "<aieco_recall>";
    let end_tag = "</aieco_recall>";
    if !content.contains(start_tag) {
        return None;
    }
    let mut queries = Vec::new();
    let mut rest = content;
    while let Some(start) = rest.find(start_tag) {
        let after = &rest[start + start_tag.len()..];
        let (inner, next_rest) = if let Some(end) = after.find(end_tag) {
            (after[..end].trim(), &after[end + end_tag.len()..])
        } else {
            (after.trim(), "")
        };
        if !inner.is_empty() {
            if let Ok(val) = serde_json::from_str::<Value>(inner) {
                if let Some(q) = val
                    .get("query")
                    .or_else(|| val.get("name"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    queries.push(q.to_string());
                } else if let Some(arr) = val.as_array() {
                    for item in arr {
                        if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                            queries.push(s.to_string());
                        }
                    }
                }
            } else {
                queries.push(inner.to_string());
            }
        }
        rest = next_rest;
    }
    if queries.is_empty() {
        None
    } else {
        Some(queries)
    }
}

pub fn strip_recall_tags(content: &str) -> String {
    let mut out = content.to_string();
    while let Some(start) = out.find("<aieco_recall>") {
        let rest = &out[start + "<aieco_recall>".len()..];
        if let Some(end_rel) = rest.find("</aieco_recall>") {
            let end = start + "<aieco_recall>".len() + end_rel + "</aieco_recall>".len();
            out.replace_range(start..end, "");
        } else {
            out.truncate(start);
            break;
        }
    }
    out.trim().to_string()
}

/// Lightweight lexical KNN similarity (word tokens + char trigrams cosine) for on-demand recall.
pub fn lexical_knn_score(query: &str, candidate: &str) -> f32 {
    use std::collections::HashMap;
    fn features(text: &str) -> HashMap<String, f32> {
        let mut map: HashMap<String, f32> = HashMap::new();
        let lower = text.to_ascii_lowercase();
        for tok in lower
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|t| t.len() >= 2)
        {
            *map.entry(format!("w:{tok}")).or_insert(0.0) += 2.0;
        }
        let chars: Vec<char> = lower.chars().collect();
        for win in chars.windows(3) {
            let tri: String = win.iter().collect();
            *map.entry(format!("t:{tri}")).or_insert(0.0) += 1.0;
        }
        map
    }
    let qf = features(query);
    let cf = features(candidate);
    if qf.is_empty() || cf.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    for (k, qv) in &qf {
        if let Some(cv) = cf.get(k) {
            dot += qv * cv;
        }
    }
    let qnorm = qf.values().map(|v| v * v).sum::<f32>().sqrt();
    let cnorm = cf.values().map(|v| v * v).sum::<f32>().sqrt();
    if qnorm == 0.0 || cnorm == 0.0 {
        0.0
    } else {
        dot / (qnorm * cnorm)
    }
}

pub fn knn_recall_memories<'a>(
    memories: &'a [SoulMemoryEntry],
    query: &str,
    top_k: usize,
) -> Vec<(f32, &'a SoulMemoryEntry)> {
    let q = query.trim();
    if q.is_empty() || memories.is_empty() || top_k == 0 {
        return Vec::new();
    }
    if matches!(q, "*" | "all" | "ALL") {
        return memories
            .iter()
            .rev()
            .take(top_k)
            .map(|m| (1.0, m))
            .collect();
    }
    let mut scored: Vec<(f32, &SoulMemoryEntry)> = memories
        .iter()
        .filter_map(|m| {
            let text = format!("{} {} {}", m.kind, m.model, m.note);
            let base = lexical_knn_score(q, &text);
            let boosted = base * (1.0 + (m.hits.min(10) as f32) * 0.03);
            (base > 0.05).then_some((boosted, m))
        })
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(top_k);
    scored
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
