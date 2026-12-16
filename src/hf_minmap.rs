//! Minimal Hugging Face model & LoRA map (`models/hf_minmap.toml`) plus
//! runtime Hugging Face downloader and auto-registrar.

use crate::config::{EngineConfig, ModelProfile, RegisteredLora};
use crate::model_package::{sanitize_model_id, save_registered_profile, scan_model_path};
use crate::runtime::load_effective_manifest;
use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const HF_MINMAP_REL_PATH: &str = "models/hf_minmap.toml";
const DEFAULT_GGUF_QUANT_PREFERENCE: [&str; 6] = [
    "q4_k_m", "q4_k_s", "q5_k_m", "q4_0", "q8_0", "q5_k_s",
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HfMinmapFile {
    pub entries: Vec<HfMinmapEntry>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HfMinmapEntry {
    pub id: String,
    #[serde(default = "default_entry_kind")]
    pub kind: String,
    pub hf_repo: String,
    pub file: Option<String>,
    pub save_as: Option<String>,
    pub mmproj_file: Option<String>,
    pub mmproj_save_as: Option<String>,
    pub vae_repo: Option<String>,
    pub vae_file: Option<String>,
    pub vae_save_as: Option<String>,
    pub encoder_ref: Option<String>,
    pub backend: Option<String>,
    pub architecture: Option<String>,
    pub capabilities: Option<Vec<String>>,
    pub device: Option<String>,
    pub gpu_layers: Option<i32>,
    pub recommended_ctx: Option<u32>,
    pub size_mib: Option<f64>,
    pub purpose: Option<String>,
    pub trigger: Option<String>,
    pub compatible_architectures: Option<Vec<String>>,
    pub compatible_models: Option<Vec<String>>,
    #[serde(default = "default_true")]
    pub shared: bool,
    #[serde(default)]
    pub primary: bool,
    #[serde(default)]
    pub default: bool,
}

fn default_true() -> bool {
    true
}

fn default_entry_kind() -> String {
    "model".to_string()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HfPullOptions {
    pub target: String,
    pub file: Option<String>,
    pub id: Option<String>,
    pub kind: Option<String>,
    pub quant: Option<String>,
    pub purpose: Option<String>,
    pub capabilities: Option<Vec<String>>,
    pub ctx: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub primary: bool,
    pub force: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfPullResult {
    pub id: String,
    pub kind: String,
    pub hf_repo: String,
    pub file: String,
    pub local_path: String,
    pub mmproj_path: Option<String>,
    pub vae_path: Option<String>,
    pub size_bytes: u64,
    pub size_mib: f64,
    pub already_present: bool,
    pub registered_in_config: bool,
    pub capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compatible_architectures: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compatible_models: Vec<String>,
    #[serde(default)]
    pub shared: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LoraInspection {
    pub is_lora: bool,
    pub compatible_architectures: Vec<String>,
    pub trigger: Option<String>,
    pub source_repo: Option<String>,
    pub tensor_count: usize,
}

pub fn normalize_arch_family(raw: &str) -> String {
    let lower = raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', '.', '/'], "_");
    if lower.contains("qwen") && (lower.contains("image") || lower.contains("edit")) {
        return "qwen_image".to_string();
    }
    if lower.contains("kontext") || lower.starts_with("flux") || lower.contains("chroma") {
        return "flux".to_string();
    }
    if lower.contains("sdxl") || lower.contains("pony") || lower.contains("illustrious") {
        return "sdxl".to_string();
    }
    if lower.contains("sd3") {
        return "sd3".to_string();
    }
    if lower.contains("sd_1_5") || lower.contains("sd15") || lower.contains("sd_15") {
        return "sd15".to_string();
    }
    lower
}

pub fn architectures_compatible(lora_arches: &[String], model_arch: Option<&str>) -> bool {
    let Some(ma) = model_arch.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let model_fam = normalize_arch_family(ma);
    lora_arches
        .iter()
        .any(|la| la.eq_ignore_ascii_case(ma) || normalize_arch_family(la) == model_fam)
}

pub fn inspect_safetensors_header_bytes(header_bytes: &[u8]) -> Result<LoraInspection> {
    let parsed: Value = serde_json::from_slice(header_bytes)
        .context("Failed to parse safetensors JSON header")?;
    let obj = parsed
        .as_object()
        .context("Safetensors header must be a JSON object")?;
    let meta = obj.get("__metadata__").and_then(Value::as_object);

    let mut tensor_count = 0usize;
    let mut is_lora = false;
    let mut has_qwen_attn = false;
    let mut has_flux_blocks = false;
    let mut has_sdxl_keys = false;
    let mut has_sd3_keys = false;
    let mut has_unet_blocks = false;

    for key in obj.keys() {
        if key == "__metadata__" {
            continue;
        }
        tensor_count += 1;
        let kl = key.to_ascii_lowercase();
        if kl.contains("lora_a")
            || kl.contains("lora_b")
            || kl.contains("lora_unet")
            || kl.contains("lora_te")
            || kl.contains("lora_down")
            || kl.contains("lora_up")
            || kl.contains(".lora.")
            || kl.ends_with(".alpha")
        {
            is_lora = true;
        }
        if kl.contains("transformer_blocks")
            && (kl.contains("add_k_proj")
                || kl.contains("add_q_proj")
                || kl.contains("add_v_proj")
                || kl.contains("to_add_out")
                || kl.contains("img_mod")
                || kl.contains("img_mlp")
                || kl.contains("txt_mod")
                || kl.contains("txt_mlp")
                || kl.contains("to_added_kv"))
        {
            has_qwen_attn = true;
        } else if kl.contains("double_blocks") || kl.contains("single_blocks") {
            has_flux_blocks = true;
        } else if kl.contains("lora_te2")
            || kl.contains("conditioner.embedders.1")
            || kl.contains("add_embedding")
        {
            has_sdxl_keys = true;
        } else if kl.contains("joint_blocks") {
            has_sd3_keys = true;
        } else if kl.contains("down_blocks") || kl.contains("up_blocks") {
            has_unet_blocks = true;
        }
    }

    let meta_arch = meta
        .and_then(|m| {
            m.get("modelspec.architecture")
                .or_else(|| m.get("ss_base_model_version"))
        })
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let meta_repo = meta
        .and_then(|m| m.get("repoId"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if !is_lora
        && meta.is_some_and(|m| {
            m.contains_key("ss_network_module")
                || meta_arch.is_some_and(|a| a.to_ascii_lowercase().contains("lora"))
        })
    {
        is_lora = true;
    }

    let mut compatible_architectures = Vec::new();
    if is_lora {
        if has_qwen_attn {
            compatible_architectures =
                vec!["qwen_image_edit".to_string(), "qwen_image".to_string()];
        } else if has_flux_blocks {
            compatible_architectures = vec!["flux".to_string(), "flux_kontext".to_string()];
        } else if has_sdxl_keys {
            compatible_architectures = vec!["sdxl".to_string()];
        } else if has_sd3_keys {
            compatible_architectures = vec!["sd3".to_string()];
        } else if has_unet_blocks {
            compatible_architectures = vec!["sd15".to_string()];
        } else if let Some(ma) = meta_arch {
            compatible_architectures = match normalize_arch_family(ma).as_str() {
                "qwen_image" => vec!["qwen_image_edit".to_string(), "qwen_image".to_string()],
                "flux" => vec!["flux".to_string(), "flux_kontext".to_string()],
                other => vec![other.to_string()],
            };
        }
    }

    Ok(LoraInspection {
        is_lora,
        compatible_architectures,
        trigger: None,
        source_repo: meta_repo,
        tensor_count,
    })
}

pub fn inspect_local_safetensors_lora(path: &Path) -> Result<LoraInspection> {
    let mut f = fs::File::open(path)?;
    let file_len = f.metadata()?.len();
    if file_len < 16 {
        bail!("Safetensors file too small: {}", path.display());
    }
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    if hdr_len == 0 || hdr_len > 64 * 1024 * 1024 {
        bail!("Invalid safetensors header length ({hdr_len}) in {}", path.display());
    }
    let mut buf = vec![0u8; hdr_len];
    f.read_exact(&mut buf)?;
    inspect_safetensors_header_bytes(&buf)
}

pub fn infer_lora_arches_from_hints(repo: &str, file: &str, tags: &[String]) -> Vec<String> {
    let mut hay = format!("{repo} {file}").to_ascii_lowercase();
    for t in tags {
        hay.push(' ');
        hay.push_str(&t.to_ascii_lowercase());
    }
    if (hay.contains("qwen") && (hay.contains("image") || hay.contains("edit")))
        || hay.contains("qie-2509")
        || hay.contains("qwen_snofs")
    {
        return vec!["qwen_image_edit".to_string(), "qwen_image".to_string()];
    }
    if hay.contains("flux") || hay.contains("kontext") || hay.contains("chroma") {
        return vec!["flux".to_string(), "flux_kontext".to_string()];
    }
    if hay.contains("sdxl") || hay.contains("pony") || hay.contains("illustrious") {
        return vec!["sdxl".to_string()];
    }
    if hay.contains("sd3") {
        return vec!["sd3".to_string()];
    }
    Vec::new()
}

pub fn matching_image_models_for_lora(
    home: &Path,
    config_path: &Path,
    arches: &[String],
    explicit_models: &[String],
) -> Result<Vec<String>> {
    let mut cfg = EngineConfig::load_existing_or_default(config_path)?;
    cfg.resolve_paths(home);
    let (manifest, _) = load_effective_manifest(home, &cfg)?;
    let mut out = Vec::new();
    for m in &manifest.models {
        if !m.enabled {
            continue;
        }
        if !(m.supports("image_generation") || m.supports("image_editing")) {
            continue;
        }
        let eff_arch = m.architecture.as_deref().unwrap_or(&m.id);
        let matches = explicit_models.iter().any(|x| x == &m.id)
            || architectures_compatible(arches, Some(eff_arch));
        if matches {
            out.push(m.id.clone());
        }
    }
    Ok(out)
}

fn check_lora_support_or_bail(
    home: &Path,
    config_path: &Path,
    label: &str,
    arches: &[String],
    explicit_models: &[String],
    force: bool,
) -> Result<Vec<String>> {
    let mut cfg = EngineConfig::load_existing_or_default(config_path)?;
    cfg.resolve_paths(home);
    let (manifest, _) = load_effective_manifest(home, &cfg)?;
    let installed_img: Vec<String> = manifest
        .models
        .iter()
        .filter(|m| m.enabled && (m.supports("image_generation") || m.supports("image_editing")))
        .map(|m| {
            format!(
                "{} (arch={})",
                m.id,
                m.architecture.as_deref().unwrap_or("unknown")
            )
        })
        .collect();
    let matches = matching_image_models_for_lora(home, config_path, arches, explicit_models)?;
    if matches.is_empty() && !force && !arches.is_empty() {
        bail!(
            "LoRA '{label}' supports architectures [{}], which is NOT supported by any enabled image model on this system (installed: {}). Pass --force to keep anyway.",
            arches.join(", "),
            if installed_img.is_empty() {
                "none".to_string()
            } else {
                installed_img.join(", ")
            }
        );
    }
    Ok(matches)
}

pub fn save_registered_lora(config_path: &Path, lora: RegisteredLora) -> Result<()> {
    let mut cfg = EngineConfig::load_or_init(config_path)?;
    cfg.loras.insert(lora.id.clone(), lora);
    cfg.save(config_path)?;
    Ok(())
}

async fn peek_hf_lora_compatibility(
    client: &Client,
    repo: &str,
    file: &str,
) -> Result<Vec<String>> {
    let mut tags = Vec::new();
    let api_url = format!("https://huggingface.co/api/models/{repo}");
    if let Ok(resp) = client.get(&api_url).send().await
        && resp.status().is_success()
        && let Ok(meta) = resp.json::<Value>().await
        && let Some(arr) = meta.get("tags").and_then(Value::as_array)
    {
        for v in arr {
            if let Some(s) = v.as_str() {
                tags.push(s.to_string());
            }
        }
    }

    if file.to_ascii_lowercase().ends_with(".safetensors") {
        let clean_file = file.trim_start_matches('/');
        let dl_url = format!("https://huggingface.co/{repo}/resolve/main/{clean_file}");
        if let Ok(resp) = client
            .get(&dl_url)
            .header("Range", "bytes=0-131071")
            .send()
            .await
            && resp.status().as_u16() == 206
            && let Ok(chunk) = resp.bytes().await
            && chunk.len() > 16
        {
            let hdr_len = u64::from_le_bytes(chunk[0..8].try_into().unwrap_or([0; 8])) as usize;
            if hdr_len > 0 && 8 + hdr_len <= chunk.len() {
                if let Ok(insp) = inspect_safetensors_header_bytes(&chunk[8..8 + hdr_len])
                    && !insp.compatible_architectures.is_empty()
                {
                    return Ok(insp.compatible_architectures);
                }
            } else if hdr_len > 0 && hdr_len <= 2 * 1024 * 1024 {
                let end = 8 + hdr_len - 1;
                if let Ok(resp2) = client
                    .get(&dl_url)
                    .header("Range", format!("bytes=8-{end}"))
                    .send()
                    .await
                    && resp2.status().as_u16() == 206
                    && let Ok(hdr_bytes) = resp2.bytes().await
                    && hdr_bytes.len() == hdr_len
                    && let Ok(insp) = inspect_safetensors_header_bytes(&hdr_bytes)
                    && !insp.compatible_architectures.is_empty()
                {
                    return Ok(insp.compatible_architectures);
                }
            }
        }
    }

    Ok(infer_lora_arches_from_hints(repo, file, &tags))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedHfTarget {
    Alias(String),
    Repo {
        repo: String,
        file: Option<String>,
    },
}

pub fn load_hf_minmap(home: &Path) -> Result<HfMinmapFile> {
    let path = home.join(HF_MINMAP_REL_PATH);
    if !path.is_file() {
        return Ok(HfMinmapFile::default());
    }
    let raw = fs::read_to_string(&path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    toml::from_str::<HfMinmapFile>(&raw)
        .with_context(|| format!("Failed to parse {}", path.display()))
}

pub fn find_minmap_entry<'a>(map: &'a HfMinmapFile, target: &str) -> Option<&'a HfMinmapEntry> {
    let needle = target.trim();
    map.entries.iter().find(|e| {
        e.id.eq_ignore_ascii_case(needle)
            || e.save_as
                .as_deref()
                .and_then(|p| Path::new(p).file_stem().and_then(|s| s.to_str()))
                .is_some_and(|stem| stem.eq_ignore_ascii_case(needle))
    })
}

pub fn parse_hf_target(raw: &str) -> Result<ParsedHfTarget> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Download target cannot be empty");
    }
    if let Some(after_host) = trimmed
        .strip_prefix("https://huggingface.co/")
        .or_else(|| trimmed.strip_prefix("http://huggingface.co/"))
    {
        let parts: Vec<&str> = after_host.split('/').filter(|s| !s.is_empty()).collect();
        if parts.len() < 2 {
            bail!("Invalid Hugging Face URL '{trimmed}' (expected https://huggingface.co/<owner>/<repo>)");
        }
        let repo = format!("{}/{}", parts[0], parts[1]);
        let file = if parts.len() >= 5 && (parts[2] == "blob" || parts[2] == "resolve") {
            Some(parts[4..].join("/"))
        } else {
            None
        };
        return Ok(ParsedHfTarget::Repo { repo, file });
    }
    let cleaned = trimmed.strip_prefix("hf://").or_else(|| trimmed.strip_prefix("hf:")).unwrap_or(trimmed);
    if cleaned.contains('/') {
        if let Some((repo, file)) = cleaned.split_once(':') {
            let clean_repo = repo.trim().trim_matches('/');
            let clean_file = file.trim().trim_start_matches('/');
            if !clean_repo.contains('/') {
                bail!("Invalid Hugging Face repo '{clean_repo}' (expected owner/repo)");
            }
            return Ok(ParsedHfTarget::Repo {
                repo: clean_repo.to_string(),
                file: (!clean_file.is_empty()).then(|| clean_file.to_string()),
            });
        }
        let clean_repo = cleaned.trim_matches('/');
        if clean_repo.split('/').count() >= 3 {
            let mut segs = clean_repo.splitn(3, '/');
            let owner = segs.next().unwrap_or("");
            let name = segs.next().unwrap_or("");
            let file = segs.next().unwrap_or("");
            return Ok(ParsedHfTarget::Repo {
                repo: format!("{owner}/{name}"),
                file: (!file.is_empty()).then(|| file.to_string()),
            });
        }
        return Ok(ParsedHfTarget::Repo {
            repo: clean_repo.to_string(),
            file: None,
        });
    }
    Ok(ParsedHfTarget::Alias(cleaned.to_string()))
}

#[derive(Debug, Clone, Deserialize)]
struct HfTreeItem {
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(rename = "type", default)]
    item_type: String,
}

pub fn select_best_hf_repo_files(
    items: &[(String, u64)],
    explicit_file: Option<&str>,
    quant_hint: Option<&str>,
) -> Result<(String, Option<String>)> {
    if let Some(req_file) = explicit_file.map(str::trim).filter(|s| !s.is_empty()) {
        let matched = items
            .iter()
            .find(|(p, _)| p == req_file || p.ends_with(&format!("/{req_file}")))
            .map(|(p, _)| p.clone())
            .unwrap_or_else(|| req_file.to_string());
        let mmproj = select_companion_mmproj(items, &matched);
        return Ok((matched, mmproj));
    }

    let mut ggufs: Vec<&(String, u64)> = items
        .iter()
        .filter(|(p, _)| {
            let lower = p.to_ascii_lowercase();
            lower.ends_with(".gguf") && !lower.contains("mmproj")
        })
        .collect();

    if !ggufs.is_empty() {
        let pref = quant_hint
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        ggufs.sort_by_key(|(p, sz)| {
            let lower = p.to_ascii_lowercase();
            let q_score = if let Some(ref q) = pref
                && lower.contains(q)
            {
                0usize
            } else {
                DEFAULT_GGUF_QUANT_PREFERENCE
                    .iter()
                    .position(|q| lower.contains(q))
                    .map(|idx| idx + 1)
                    .unwrap_or(99)
            };
            let shard_rank = parse_shard_part_index(p).unwrap_or(1);
            (q_score, shard_rank, *sz)
        });
        let main = ggufs[0].0.clone();
        let mmproj = select_companion_mmproj(items, &main);
        return Ok((main, mmproj));
    }

    for ext in [".safetensors", ".onnx", ".pth", ".ckpt"] {
        let mut matches: Vec<&(String, u64)> = items
            .iter()
            .filter(|(p, _)| p.to_ascii_lowercase().ends_with(ext))
            .collect();
        if !matches.is_empty() {
            matches.sort_by(|a, b| b.1.cmp(&a.1));
            return Ok((matches[0].0.clone(), None));
        }
    }

    bail!("No downloadable .gguf, .safetensors, .onnx, .pth, or .ckpt files found in repository")
}

fn parse_shard_part_index(path: &str) -> Option<u32> {
    let fname = Path::new(path).file_stem()?.to_str()?;
    let idx = fname.rfind("-of-")?;
    let before = &fname[..idx];
    let dash = before.rfind('-')?;
    before[dash + 1..].parse::<u32>().ok()
}

pub fn collect_gguf_shards(items: &[(String, u64)], main_file: &str) -> Vec<(String, u64)> {
    let Some(stem) = Path::new(main_file).file_stem().and_then(|s| s.to_str()) else {
        return Vec::new();
    };
    let Some(of_pos) = stem.rfind("-of-") else {
        return Vec::new();
    };
    let before_of = &stem[..of_pos];
    let Some(part_dash) = before_of.rfind('-') else {
        return Vec::new();
    };
    if !before_of[part_dash + 1..].chars().all(|c| c.is_ascii_digit()) {
        return Vec::new();
    }
    let prefix_stem = &before_of[..part_dash];
    let parent = Path::new(main_file).parent();
    let mut shards: Vec<(String, u64)> = items
        .iter()
        .filter(|(p, _)| {
            Path::new(p).parent() == parent
                && Path::new(p)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.starts_with(prefix_stem) && s.contains("-of-"))
        })
        .cloned()
        .collect();
    shards.sort_by_key(|(p, _)| parse_shard_part_index(p).unwrap_or(0));
    shards
}

fn check_free_disk_for_bytes(dest: &Path, required_bytes: u64, force: bool) -> Result<()> {
    if force || required_bytes == 0 {
        return Ok(());
    }
    let mut probe = dest.parent().unwrap_or(dest).to_path_buf();
    while !probe.exists() {
        if let Some(p) = probe.parent() {
            probe = p.to_path_buf();
        } else {
            break;
        }
    }
    if let Ok(out) = std::process::Command::new("df")
        .args(["-B1", "-P"])
        .arg(&probe)
        .output()
        && out.status.success()
    {
        let stdout = String::from_utf8_lossy(&out.stdout);
        if let Some(line) = stdout.lines().nth(1) {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if let Some(avail) = cols.get(3).and_then(|s| s.parse::<u64>().ok())
                && required_bytes > avail
            {
                let req_gib = (required_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
                let avail_gib = (avail as f64) / (1024.0 * 1024.0 * 1024.0);
                bail!(
                    "Download requires {req_gib:.1} GiB free space on {}, but only {avail_gib:.1} GiB is available. Pick a smaller --quant (e.g. Q2_K / Q3_K_M) or pass --force.",
                    probe.display()
                );
            }
        }
    }
    Ok(())
}

async fn auto_resolve_gguf_repo_if_needed(
    client: &Client,
    repo: &str,
    tree: &[(String, u64)],
    explicit_file: Option<&str>,
    is_lora_hint: bool,
) -> Option<(String, Vec<(String, u64)>)> {
    if explicit_file.is_some() || is_lora_hint {
        return None;
    }
    let has_direct_runnable = tree.iter().any(|(p, _)| {
        let l = p.to_ascii_lowercase();
        l.ends_with(".gguf") || l.ends_with(".onnx") || l.ends_with(".pth") || l == "model_index.json"
    });
    if has_direct_runnable {
        return None;
    }
    let leaf = repo.split('/').next_back().unwrap_or(repo);
    let search_q = format!("{leaf}-GGUF");
    let url = format!("https://huggingface.co/api/models?search={search_q}&limit=12");
    let resp = client.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let list: Vec<Value> = resp.json().await.ok()?;
    let leaf_low = leaf.to_ascii_lowercase();
    let expected_suffix = format!("/{leaf_low}-gguf");
    let mut candidates: Vec<String> = list
        .iter()
        .filter_map(|v| v.get("id").and_then(Value::as_str).map(str::to_string))
        .filter(|id| id.to_ascii_lowercase().ends_with(&expected_suffix))
        .collect();
    let preferred_owners = ["unsloth/", "bartowski/", "ggml-org/", "mradermacher/"];
    candidates.sort_by_key(|id| {
        let low = id.to_ascii_lowercase();
        preferred_owners
            .iter()
            .position(|org| low.starts_with(org))
            .unwrap_or(99)
    });
    for cand in candidates {
        if let Ok(cand_tree) = fetch_hf_repo_tree(client, &cand).await
            && cand_tree
                .iter()
                .any(|(p, _)| p.to_ascii_lowercase().ends_with(".gguf"))
        {
            return Some((cand, cand_tree));
        }
    }
    None
}

fn select_companion_mmproj(items: &[(String, u64)], main_file: &str) -> Option<String> {
    if !main_file.to_ascii_lowercase().ends_with(".gguf") {
        return None;
    }
    let mut mmprojs: Vec<&(String, u64)> = items
        .iter()
        .filter(|(p, _)| {
            let lower = p.to_ascii_lowercase();
            lower.ends_with(".gguf") && lower.contains("mmproj")
        })
        .collect();
    if mmprojs.is_empty() {
        return None;
    }
    mmprojs.sort_by_key(|(p, sz)| {
        let lower = p.to_ascii_lowercase();
        let rank = if lower.contains("q8_0") {
            0usize
        } else if lower.contains("f16") {
            1
        } else if lower.contains("bf16") {
            2
        } else {
            3
        };
        (rank, *sz)
    });
    Some(mmprojs[0].0.clone())
}

fn build_hf_http_client() -> Result<Client> {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Ok(tok) = std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGINGFACE_HUB_TOKEN"))
        && !tok.trim().is_empty()
        && let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", tok.trim()))
    {
        headers.insert(reqwest::header::AUTHORIZATION, val);
    }
    Ok(Client::builder()
        .user_agent("AIEcosystem-HF-Minmap/0.1")
        .default_headers(headers)
        .build()?)
}

async fn fetch_hf_repo_tree(client: &Client, repo: &str) -> Result<Vec<(String, u64)>> {
    let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=1");
    let resp = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("Failed querying Hugging Face repo '{repo}'"))?;
    let status = resp.status();
    if !status.is_success() {
        let msg = resp.text().await.unwrap_or_default();
        bail!(
            "Hugging Face API returned {status} for '{repo}': {}",
            msg.chars().take(200).collect::<String>()
        );
    }
    let items: Vec<HfTreeItem> = resp
        .json()
        .await
        .with_context(|| format!("Invalid JSON from Hugging Face tree API for '{repo}'"))?;
    Ok(items
        .into_iter()
        .filter(|it| it.item_type.is_empty() || it.item_type == "file")
        .map(|it| (it.path, it.size))
        .collect())
}

pub fn validate_downloaded_file(path: &Path) -> Result<()> {
    let mut f = fs::File::open(path)
        .with_context(|| format!("Failed to open downloaded file {}", path.display()))?;
    let len = f.metadata()?.len();
    if len < 16 {
        bail!("Downloaded file {} is empty or truncated ({len} bytes)", path.display());
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "gguf" {
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            bail!("Invalid GGUF header in {}", path.display());
        }
    } else if ext == "safetensors" {
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        if hdr_len == 0 || hdr_len > 64 * 1024 * 1024 {
            bail!("Invalid safetensors header length ({hdr_len}) in {}", path.display());
        }
        let mut hdr_bytes = vec![0u8; hdr_len.min(1024 * 1024)];
        let read_n = f.read(&mut hdr_bytes)?;
        if read_n == 0 || hdr_bytes[0] != b'{' {
            f.seek(SeekFrom::Start(8))?;
            bail!("Invalid safetensors JSON header in {}", path.display());
        }
    }
    Ok(())
}

async fn download_hf_file(client: &Client, repo: &str, file_path: &str, dest: &Path, force: bool) -> Result<bool> {
    if !force && dest.is_file() && validate_downloaded_file(dest).is_ok() {
        return Ok(true);
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let clean_file = file_path.trim_start_matches('/');
    let url = format!("https://huggingface.co/{repo}/resolve/main/{clean_file}");
    let tmp = dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));

    let mut resp = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("Failed downloading {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        bail!(
            "HTTP {status} downloading {url}: {}",
            body.chars().take(200).collect::<String>()
        );
    }

    {
        let mut out = fs::File::create(&tmp)
            .with_context(|| format!("Failed to create temporary file {}", tmp.display()))?;
        while let Some(chunk) = resp.chunk().await? {
            out.write_all(&chunk)?;
        }
        out.flush()?;
    }

    // Validate on the final filename extension semantics by peeking magic directly
    validate_file_magic_for_ext(&tmp, dest.extension().and_then(|e| e.to_str()).unwrap_or(""))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o644));
    }
    fs::rename(&tmp, dest)?;
    Ok(false)
}

fn validate_file_magic_for_ext(path: &Path, target_ext: &str) -> Result<()> {
    let mut f = fs::File::open(path)?;
    let len = f.metadata()?.len();
    if len < 16 {
        bail!("Downloaded file is truncated ({len} bytes)");
    }
    match target_ext.to_ascii_lowercase().as_str() {
        "gguf" => {
            let mut magic = [0u8; 4];
            f.read_exact(&mut magic)?;
            if &magic != b"GGUF" {
                bail!("Downloaded file does not have GGUF magic header");
            }
        }
        "safetensors" => {
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            if hdr_len == 0 || hdr_len > 64 * 1024 * 1024 {
                bail!("Invalid safetensors header size ({hdr_len})");
            }
        }
        _ => {}
    }
    Ok(())
}

pub fn minmap_status_json(home: &Path, config_path: &Path) -> Result<Value> {
    let map = load_hf_minmap(home)?;
    let mut cfg = EngineConfig::load_existing_or_default(config_path)?;
    cfg.resolve_paths(home);
    let manifest_opt = load_effective_manifest(home, &cfg).ok();
    let entries: Vec<Value> = map
        .entries
        .iter()
        .map(|entry| {
            let default_rel = default_save_rel_for(entry);
            let rel = entry.save_as.as_deref().unwrap_or(&default_rel);
            let abs = home.join(rel);
            let mut installed = abs.is_file() && validate_downloaded_file(&abs).is_ok();
            let mut resolved_rel = rel.to_string();
            if !installed
                && !entry.kind.eq_ignore_ascii_case("lora")
                && let Some((ref man, _)) = manifest_opt
                && let Some(m) = man.models.iter().find(|m| m.id == entry.id)
            {
                let man_abs = if Path::new(&m.path).is_absolute() {
                    PathBuf::from(&m.path)
                } else {
                    home.join(&m.path)
                };
                if man_abs.is_file() && validate_downloaded_file(&man_abs).is_ok() {
                    installed = true;
                    resolved_rel = m.path.clone();
                }
            }
            let registered = if entry.kind.eq_ignore_ascii_case("lora") {
                installed || cfg.loras.contains_key(&entry.id)
            } else {
                cfg.models.contains_key(&entry.id) || installed
            };
            let arches = entry
                .compatible_architectures
                .clone()
                .unwrap_or_default();
            let explicit_models = entry.compatible_models.clone().unwrap_or_default();
            let compat_models = if entry.kind.eq_ignore_ascii_case("lora") {
                matching_image_models_for_lora(home, config_path, &arches, &explicit_models)
                    .unwrap_or(explicit_models)
            } else {
                Vec::new()
            };
            json!({
                "id": entry.id,
                "kind": entry.kind,
                "hf_repo": entry.hf_repo,
                "file": entry.file,
                "local_path": resolved_rel,
                "installed": installed,
                "registered": registered,
                "primary": entry.primary,
                "default": entry.default,
                "compatible_architectures": arches,
                "compatible_models": compat_models,
                "shared": entry.shared,
                "capabilities": entry.capabilities.clone().unwrap_or_default(),
                "size_mib": entry.size_mib,
                "purpose": entry.purpose,
                "trigger": entry.trigger,
            })
        })
        .collect();
    Ok(json!({
        "minmap_path": home.join(HF_MINMAP_REL_PATH).display().to_string(),
        "count": entries.len(),
        "installed_count": entries.iter().filter(|e| e["installed"] == true).count(),
        "entries": entries,
    }))
}

fn default_save_rel_for(entry: &HfMinmapEntry) -> String {
    let fname = entry
        .file
        .as_deref()
        .and_then(|f| Path::new(f).file_name().and_then(|s| s.to_str()))
        .unwrap_or("weights.bin");
    if entry.kind.eq_ignore_ascii_case("lora") {
        format!("models/utils/image_gen/loras/{}.safetensors", entry.id)
    } else {
        format!("models/imported/{}/{}", entry.id, fname)
    }
}

pub async fn pull_batch_from_minmap(
    home: &Path,
    config_path: &Path,
    batch: &str,
    force: bool,
) -> Result<Vec<HfPullResult>> {
    let map = load_hf_minmap(home)?;
    let client = build_hf_http_client()?;
    let norm = batch.trim().to_ascii_lowercase();
    let targets: Vec<&HfMinmapEntry> = match norm.as_str() {
        "default" | "defaults" | "all-default" | "all_default" => {
            map.entries.iter().filter(|e| e.default).collect()
        }
        "all-loras" | "all_loras" | "loras" => map
            .entries
            .iter()
            .filter(|e| e.kind.eq_ignore_ascii_case("lora"))
            .collect(),
        _ => bail!(
            "Unknown batch download target '{batch}'. Expected 'default' or 'all-loras'."
        ),
    };
    if targets.is_empty() {
        bail!("No entries in hf_minmap.toml matched batch '{batch}'.");
    }
    let mut results = Vec::with_capacity(targets.len());
    for entry in targets {
        let mut e_opts = HfPullOptions {
            target: entry.id.clone(),
            force,
            ..Default::default()
        };
        if entry.primary {
            e_opts.primary = true;
        }
        results.push(pull_minmap_entry(home, config_path, &client, &map, entry, &e_opts).await?);
    }
    Ok(results)
}

pub async fn pull_from_minmap_or_hf(
    home: &Path,
    config_path: &Path,
    mut opts: HfPullOptions,
) -> Result<HfPullResult> {
    let map = load_hf_minmap(home)?;
    if opts.target.trim().eq_ignore_ascii_case("primary") {
        let cfg = EngineConfig::load_existing_or_default(config_path)?;
        let primary_entry = cfg
            .primary_model
            .as_deref()
            .and_then(|pid| find_minmap_entry(&map, pid))
            .or_else(|| map.entries.iter().find(|e| e.primary))
            .context("No primary model entry found in models/hf_minmap.toml")?;
        opts.target = primary_entry.id.clone();
        opts.primary = true;
    }
    let parsed = parse_hf_target(&opts.target)?;
    let client = build_hf_http_client()?;

    match parsed {
        ParsedHfTarget::Alias(alias) => {
            if let Some(entry) = find_minmap_entry(&map, &alias) {
                return pull_minmap_entry(home, config_path, &client, &map, entry, &opts).await;
            }
            bail!(
                "'{alias}' was not found in {}. Pass a full Hugging Face repo like 'owner/repo' (e.g. deepseek-ai/DeepSeek-V4.1-Flash-1214) or check available aliases with 'aieco hf minmap'.",
                home.join(HF_MINMAP_REL_PATH).display()
            );
        }
        ParsedHfTarget::Repo { mut repo, file } => {
            let explicit_file = opts.file.as_deref().or(file.as_deref());
            let mut tree = fetch_hf_repo_tree(&client, &repo).await?;
            let is_lora_hint = opts
                .kind
                .as_deref()
                .is_some_and(|k| k.eq_ignore_ascii_case("lora"))
                || opts
                    .capabilities
                    .as_ref()
                    .is_some_and(|c| c.iter().any(|x| x == "lora"))
                || repo.to_ascii_lowercase().contains("lora");
            if let Some((resolved_repo, resolved_tree)) =
                auto_resolve_gguf_repo_if_needed(&client, &repo, &tree, explicit_file, is_lora_hint)
                    .await
            {
                eprintln!(
                    "Resolved runnable GGUF repository '{resolved_repo}' for Hugging Face repo '{repo}'"
                );
                repo = resolved_repo;
                tree = resolved_tree;
            }
            let (chosen_file, auto_mmproj) =
                select_best_hf_repo_files(&tree, explicit_file, opts.quant.as_deref())?;

            let shards = if !is_lora_hint && chosen_file.to_ascii_lowercase().ends_with(".gguf") {
                collect_gguf_shards(&tree, &chosen_file)
            } else {
                Vec::new()
            };
            let needed_bytes: u64 = if !shards.is_empty() {
                shards.iter().map(|(_, s)| *s).sum()
            } else {
                tree.iter()
                    .find(|(p, _)| p == &chosen_file)
                    .map(|(_, s)| *s)
                    .unwrap_or(0)
            };

            let repo_leaf = repo.split('/').next_back().unwrap_or("hf_model");
            let inferred_stem = Path::new(&chosen_file)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(repo_leaf);
            let is_lora = opts
                .kind
                .as_deref()
                .is_some_and(|k| k.eq_ignore_ascii_case("lora"))
                || opts
                    .capabilities
                    .as_ref()
                    .is_some_and(|c| c.iter().any(|x| x == "lora"))
                || (chosen_file.to_ascii_lowercase().ends_with(".safetensors")
                    && (repo.to_ascii_lowercase().contains("lora")
                        || chosen_file.to_ascii_lowercase().contains("lora")));

            if is_lora {
                let lora_stem = opts
                    .id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(inferred_stem)
                    .to_string();
                let pre_arches = peek_hf_lora_compatibility(&client, &repo, &chosen_file).await?;
                if !pre_arches.is_empty() {
                    check_lora_support_or_bail(
                        home,
                        config_path,
                        &lora_stem,
                        &pre_arches,
                        &[],
                        opts.force,
                    )?;
                }
                let ext = Path::new(&chosen_file)
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("safetensors");
                let rel_dest = format!("models/utils/image_gen/loras/{lora_stem}.{ext}");
                let dest = home.join(&rel_dest);
                check_free_disk_for_bytes(&dest, needed_bytes, opts.force)?;
                let already =
                    download_hf_file(&client, &repo, &chosen_file, &dest, opts.force).await?;
                return finalize_shared_lora_download(
                    home,
                    config_path,
                    SharedLoraFinalizeParams {
                        id: lora_stem,
                        hf_repo: repo,
                        file: chosen_file,
                        rel_dest,
                        dest: &dest,
                        already,
                        hint_arches: pre_arches,
                        explicit_models: Vec::new(),
                        purpose: opts.purpose.clone(),
                        trigger: None,
                        capabilities: opts
                            .capabilities
                            .clone()
                            .unwrap_or_else(|| vec!["lora".to_string()]),
                        shared_policy: true,
                        force: opts.force,
                    },
                );
            }

            let model_id = opts
                .id
                .as_deref()
                .map(sanitize_model_id)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| sanitize_model_id(repo_leaf));
            let file_name = Path::new(&chosen_file)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.gguf");
            let rel_dest = format!("models/imported/{model_id}/{file_name}");
            let dest = home.join(&rel_dest);
            check_free_disk_for_bytes(&dest, needed_bytes, opts.force)?;
            let mut already = true;
            if shards.len() > 1 {
                for (shard_path, _) in &shards {
                    let sname = Path::new(shard_path)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("shard.gguf");
                    let shard_dest = home.join(format!("models/imported/{model_id}/{sname}"));
                    let was_there =
                        download_hf_file(&client, &repo, shard_path, &shard_dest, opts.force)
                            .await?;
                    already &= was_there;
                }
            } else {
                already = download_hf_file(&client, &repo, &chosen_file, &dest, opts.force).await?;
            }

            let mut mmproj_rel: Option<String> = None;
            if let Some(ref mm_file) = auto_mmproj {
                let mm_name = Path::new(mm_file)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("mmproj.gguf");
                let mm_rel = format!("models/imported/{model_id}/{mm_name}");
                download_hf_file(&client, &repo, mm_file, &home.join(&mm_rel), opts.force).await?;
                mmproj_rel = Some(mm_rel);
            }

            let scanned = scan_model_path(&dest)?;
            let caps = opts.capabilities.clone().unwrap_or(scanned.capabilities);
            let bytes = fs::metadata(&dest)?.len();
            let size_mib = (bytes as f64) / (1024.0 * 1024.0);
            let profile = ModelProfile {
                schema_version: 1,
                id: model_id.clone(),
                backend: Some(scanned.backend),
                provider: None,
                remote_model: None,
                base_url: None,
                api_key_env: None,
                secret_ref: None,
                path: rel_dest.clone(),
                mmproj_path: mmproj_rel.clone(),
                vae_path: None,
                clip_l_path: None,
                lora_dir: None,
                default_loras: None,
                encoder_model_id: None,
                prompt_model_id: None,
                purpose: opts
                    .purpose
                    .clone()
                    .or_else(|| Some(format!("Hugging Face {repo}/{file_name}"))),
                size_mib: Some(size_mib),
                mmproj_size_mib: mmproj_rel
                    .as_deref()
                    .and_then(|p| fs::metadata(home.join(p)).ok())
                    .map(|m| (m.len() as f64) / (1024.0 * 1024.0)),
                tier: Some("on_demand".to_string()),
                capabilities: Some(caps.clone()),
                architecture: None,
                recommended_ctx: opts.ctx.or(scanned.recommended_ctx),
                gpu_layers: opts.gpu_layers.or(scanned.gpu_layers),
                kv_in_ram: Some(true),
                kv_cache_type: None,
                set_as_primary: opts.primary.then_some(true),
            };
            save_registered_profile(home, config_path, &profile, opts.primary)?;

            Ok(HfPullResult {
                id: model_id,
                kind: "model".to_string(),
                hf_repo: repo,
                file: chosen_file,
                local_path: rel_dest,
                mmproj_path: mmproj_rel,
                vae_path: None,
                size_bytes: bytes,
                size_mib,
                already_present: already,
                registered_in_config: true,
                capabilities: caps,
                compatible_architectures: Vec::new(),
                compatible_models: Vec::new(),
                shared: false,
            })
        }
    }
}

struct SharedLoraFinalizeParams<'a> {
    id: String,
    hf_repo: String,
    file: String,
    rel_dest: String,
    dest: &'a Path,
    already: bool,
    hint_arches: Vec<String>,
    explicit_models: Vec<String>,
    purpose: Option<String>,
    trigger: Option<String>,
    capabilities: Vec<String>,
    shared_policy: bool,
    force: bool,
}

fn finalize_shared_lora_download(
    home: &Path,
    config_path: &Path,
    params: SharedLoraFinalizeParams<'_>,
) -> Result<HfPullResult> {
    let mut arches = params.hint_arches;
    if params
        .dest
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        && let Ok(insp) = inspect_local_safetensors_lora(params.dest)
        && !insp.compatible_architectures.is_empty()
    {
        arches = insp.compatible_architectures;
    }
    let compat_res = check_lora_support_or_bail(
        home,
        config_path,
        &params.id,
        &arches,
        &params.explicit_models,
        params.force,
    );
    let compatible_models = match compat_res {
        Ok(m) => m,
        Err(err) => {
            if !params.already {
                let _ = fs::remove_file(params.dest);
            }
            return Err(err);
        }
    };
    let bytes = fs::metadata(params.dest)?.len();
    let size_mib = (bytes as f64) / (1024.0 * 1024.0);
    let shared = params.shared_policy || compatible_models.len() > 1;
    save_registered_lora(
        config_path,
        RegisteredLora {
            id: params.id.clone(),
            path: params.rel_dest.clone(),
            compatible_architectures: arches.clone(),
            compatible_models: compatible_models.clone(),
            hf_repo: Some(params.hf_repo.clone()),
            purpose: params.purpose,
            trigger: params.trigger,
            capabilities: params.capabilities.clone(),
            shared,
            size_mib: Some(size_mib),
        },
    )?;

    Ok(HfPullResult {
        id: params.id,
        kind: "lora".to_string(),
        hf_repo: params.hf_repo,
        file: params.file,
        local_path: params.rel_dest,
        mmproj_path: None,
        vae_path: None,
        size_bytes: bytes,
        size_mib,
        already_present: params.already,
        registered_in_config: true,
        capabilities: params.capabilities,
        compatible_architectures: arches,
        compatible_models,
        shared,
    })
}

async fn pull_minmap_entry(
    home: &Path,
    config_path: &Path,
    client: &Client,
    map: &HfMinmapFile,
    entry: &HfMinmapEntry,
    opts: &HfPullOptions,
) -> Result<HfPullResult> {
    if !opts.force && !entry.kind.eq_ignore_ascii_case("lora") {
        let mut chk_cfg = EngineConfig::load_existing_or_default(config_path)?;
        chk_cfg.resolve_paths(home);
        if let Ok((man, _)) = load_effective_manifest(home, &chk_cfg)
            && let Some(m) = man.models.iter().find(|m| m.id == entry.id)
        {
            let mpath = if Path::new(&m.path).is_absolute() {
                PathBuf::from(&m.path)
            } else {
                home.join(&m.path)
            };
            let mm_ok = m.mmproj_path.as_deref().is_none_or(|p| {
                let mp = if Path::new(p).is_absolute() {
                    PathBuf::from(p)
                } else {
                    home.join(p)
                };
                mp.is_file()
            });
            let vae_ok = m.vae_path.as_deref().is_none_or(|p| {
                let vp = if Path::new(p).is_absolute() {
                    PathBuf::from(p)
                } else {
                    home.join(p)
                };
                vp.is_file()
            });
            if mpath.is_file() && validate_downloaded_file(&mpath).is_ok() && mm_ok && vae_ok {
                if opts.primary {
                    let mut raw_cfg = EngineConfig::load_or_init(config_path)?;
                    raw_cfg.primary_model = Some(m.id.clone());
                    raw_cfg.save(config_path)?;
                }
                let bytes = fs::metadata(&mpath)?.len();
                return Ok(HfPullResult {
                    id: m.id.clone(),
                    kind: "model".to_string(),
                    hf_repo: entry.hf_repo.clone(),
                    file: mpath
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("model.bin")
                        .to_string(),
                    local_path: m.path.clone(),
                    mmproj_path: m.mmproj_path.clone(),
                    vae_path: m.vae_path.clone(),
                    size_bytes: bytes,
                    size_mib: (bytes as f64) / (1024.0 * 1024.0),
                    already_present: true,
                    registered_in_config: opts.primary,
                    capabilities: m.capabilities.clone().unwrap_or_default(),
                    compatible_architectures: Vec::new(),
                    compatible_models: Vec::new(),
                    shared: false,
                });
            }
        }
    }
    if entry.kind.eq_ignore_ascii_case("lora") {
        let entry_arches = entry.compatible_architectures.clone().unwrap_or_default();
        let entry_models = entry.compatible_models.clone().unwrap_or_default();
        if !entry_arches.is_empty() || !entry_models.is_empty() {
            check_lora_support_or_bail(
                home,
                config_path,
                &entry.id,
                &entry_arches,
                &entry_models,
                opts.force,
            )?;
        }
    }
    let chosen_file = match opts.file.as_deref().or(entry.file.as_deref()) {
        Some(f) => f.to_string(),
        None => {
            let tree = fetch_hf_repo_tree(client, &entry.hf_repo).await?;
            select_best_hf_repo_files(&tree, None, opts.quant.as_deref())?.0
        }
    };
    let default_rel = default_save_rel_for(entry);
    let rel_dest = entry.save_as.as_deref().unwrap_or(&default_rel).to_string();
    let dest = home.join(&rel_dest);
    let already = download_hf_file(client, &entry.hf_repo, &chosen_file, &dest, opts.force).await?;

    let mut mmproj_rel: Option<String> = None;
    if let Some(ref mm_file) = entry.mmproj_file {
        let mm_rel = entry
            .mmproj_save_as
            .clone()
            .unwrap_or_else(|| format!("models/imported/{}/{}", entry.id, mm_file));
        download_hf_file(client, &entry.hf_repo, mm_file, &home.join(&mm_rel), opts.force).await?;
        mmproj_rel = Some(mm_rel);
    }

    let mut vae_rel: Option<String> = None;
    if let Some(ref v_file) = entry.vae_file {
        let v_repo = entry.vae_repo.as_deref().unwrap_or(&entry.hf_repo);
        let v_rel = entry
            .vae_save_as
            .clone()
            .unwrap_or_else(|| format!("models/utils/image_gen/vae/{}", Path::new(v_file).file_name().and_then(|s| s.to_str()).unwrap_or("vae.safetensors")));
        download_hf_file(client, v_repo, v_file, &home.join(&v_rel), opts.force).await?;
        vae_rel = Some(v_rel);
    }

    if let Some(ref enc_id) = entry.encoder_ref
        && let Some(enc_entry) = find_minmap_entry(map, enc_id)
    {
        let enc_opts = HfPullOptions {
            target: enc_entry.id.clone(),
            force: opts.force,
            ..Default::default()
        };
        Box::pin(pull_minmap_entry(home, config_path, client, map, enc_entry, &enc_opts)).await?;
    }

    let bytes = fs::metadata(&dest)?.len();
    let size_mib = (bytes as f64) / (1024.0 * 1024.0);
    let caps = opts
        .capabilities
        .clone()
        .or_else(|| entry.capabilities.clone())
        .unwrap_or_else(|| vec!["chat".to_string()]);

    if entry.kind.eq_ignore_ascii_case("lora") {
        return finalize_shared_lora_download(
            home,
            config_path,
            SharedLoraFinalizeParams {
                id: entry.id.clone(),
                hf_repo: entry.hf_repo.clone(),
                file: chosen_file,
                rel_dest,
                dest: &dest,
                already,
                hint_arches: entry.compatible_architectures.clone().unwrap_or_default(),
                explicit_models: entry.compatible_models.clone().unwrap_or_default(),
                purpose: opts.purpose.clone().or_else(|| entry.purpose.clone()),
                trigger: entry.trigger.clone(),
                capabilities: caps,
                shared_policy: entry.shared,
                force: opts.force,
            },
        );
    }

    let model_id = opts
        .id
        .as_deref()
        .map(sanitize_model_id)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| entry.id.clone());
    let manifest_already_defines = home
        .join("models/manifest.toml")
        .is_file()
        && fs::read_to_string(home.join("models/manifest.toml"))
            .map(|txt| txt.contains(&format!("id = \"{}\"", model_id)))
            .unwrap_or(false);

    let mut registered = false;
    if !manifest_already_defines || opts.primary || opts.id.is_some() {
        let profile = ModelProfile {
            schema_version: 1,
            id: model_id.clone(),
            backend: entry.backend.clone().or_else(|| Some("llama".to_string())),
            provider: None,
            remote_model: None,
            base_url: None,
            api_key_env: None,
            secret_ref: None,
            path: rel_dest.clone(),
            mmproj_path: mmproj_rel.clone(),
            vae_path: vae_rel.clone(),
            clip_l_path: None,
            lora_dir: None,
            default_loras: None,
            encoder_model_id: entry.encoder_ref.clone(),
            prompt_model_id: None,
            purpose: opts.purpose.clone().or_else(|| entry.purpose.clone()),
            size_mib: Some(size_mib),
            mmproj_size_mib: mmproj_rel
                .as_deref()
                .and_then(|p| fs::metadata(home.join(p)).ok())
                .map(|m| (m.len() as f64) / (1024.0 * 1024.0)),
            tier: Some("on_demand".to_string()),
            capabilities: Some(caps.clone()),
            architecture: entry.architecture.clone(),
            recommended_ctx: opts.ctx.or(entry.recommended_ctx),
            gpu_layers: opts.gpu_layers.or(entry.gpu_layers),
            kv_in_ram: Some(true),
            kv_cache_type: None,
            set_as_primary: opts.primary.then_some(true),
        };
        save_registered_profile(home, config_path, &profile, opts.primary)?;
        registered = true;
    }

    Ok(HfPullResult {
        id: model_id,
        kind: "model".to_string(),
        hf_repo: entry.hf_repo.clone(),
        file: chosen_file,
        local_path: rel_dest,
        mmproj_path: mmproj_rel,
        vae_path: vae_rel,
        size_bytes: bytes,
        size_mib,
        already_present: already,
        registered_in_config: registered,
        capabilities: caps,
        compatible_architectures: Vec::new(),
        compatible_models: Vec::new(),
        shared: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minmap_aliases_repos_and_hf_urls() {
        assert_eq!(
            parse_hf_target("qwen-edit-skin").unwrap(),
            ParsedHfTarget::Alias("qwen-edit-skin".to_string())
        );
        assert_eq!(
            parse_hf_target("unsloth/Qwen3-0.6B-GGUF").unwrap(),
            ParsedHfTarget::Repo {
                repo: "unsloth/Qwen3-0.6B-GGUF".to_string(),
                file: None
            }
        );
        assert_eq!(
            parse_hf_target("unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q4_K_M.gguf").unwrap(),
            ParsedHfTarget::Repo {
                repo: "unsloth/Qwen3-0.6B-GGUF".to_string(),
                file: Some("Qwen3-0.6B-Q4_K_M.gguf".to_string())
            }
        );
        assert_eq!(
            parse_hf_target("https://huggingface.co/owner/repo/blob/main/weights/model.gguf").unwrap(),
            ParsedHfTarget::Repo {
                repo: "owner/repo".to_string(),
                file: Some("weights/model.gguf".to_string())
            }
        );
    }

    #[test]
    fn selects_preferred_quant_and_companion_mmproj() {
        let items = vec![
            ("model-Q8_0.gguf".to_string(), 900),
            ("model-Q4_K_M.gguf".to_string(), 400),
            ("mmproj-BF16.gguf".to_string(), 200),
            ("mmproj-Q8_0.gguf".to_string(), 100),
        ];
        let (main, mm) = select_best_hf_repo_files(&items, None, None).unwrap();
        assert_eq!(main, "model-Q4_K_M.gguf");
        assert_eq!(mm.as_deref(), Some("mmproj-Q8_0.gguf"));

        let (q8, _) = select_best_hf_repo_files(&items, None, Some("Q8_0")).unwrap();
        assert_eq!(q8, "model-Q8_0.gguf");
    }

    #[test]
    fn loads_repo_minmap_and_resolves_alias() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let map = load_hf_minmap(root).unwrap();
        assert!(find_minmap_entry(&map, "qwen3_0_6b").is_some());
        assert!(find_minmap_entry(&map, "qwen3_vl_4b_primary").is_some_and(|e| e.primary && e.default));
        assert!(find_minmap_entry(&map, "qwen-edit-skin").is_some());
        assert!(find_minmap_entry(&map, "qwen_image_edit").is_some());
        assert!(map.entries.iter().filter(|e| e.default).count() >= 10);
    }

    #[test]
    fn collects_all_sharded_gguf_parts() {
        let items = vec![
            ("UD-Q4_K_XL/Model-00002-of-00003.gguf".to_string(), 100),
            ("UD-Q4_K_XL/Model-00001-of-00003.gguf".to_string(), 10),
            ("UD-Q4_K_XL/Model-00003-of-00003.gguf".to_string(), 50),
            ("Q8_0/Model-Q8_0.gguf".to_string(), 200),
        ];
        let (main, _) = select_best_hf_repo_files(&items, None, Some("Q4_K_XL")).unwrap();
        assert_eq!(main, "UD-Q4_K_XL/Model-00001-of-00003.gguf");
        let shards = collect_gguf_shards(&items, &main);
        assert_eq!(shards.len(), 3);
        assert_eq!(shards[0].0, "UD-Q4_K_XL/Model-00001-of-00003.gguf");
        assert_eq!(shards[2].0, "UD-Q4_K_XL/Model-00003-of-00003.gguf");
    }

    #[test]
    fn detects_safetensors_lora_architectures_from_tensor_keys() {
        let qwen_hdr = serde_json::json!({
            "__metadata__": {"ss_base_model_version": "sd_1.5"},
            "diffusion_model.transformer_blocks.0.attn.add_k_proj.lora_A.weight": {"dtype": "BF16", "shape": [16, 3072], "data_offsets": [0, 1]}
        });
        let qwen_insp = inspect_safetensors_header_bytes(qwen_hdr.to_string().as_bytes()).unwrap();
        assert!(qwen_insp.is_lora);
        assert!(architectures_compatible(&qwen_insp.compatible_architectures, Some("qwen_image_edit")));
        assert!(!architectures_compatible(&qwen_insp.compatible_architectures, Some("flux1_kontext")));

        let flux_hdr = serde_json::json!({
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight": {"dtype": "BF16", "shape": [16, 3072], "data_offsets": [0, 1]}
        });
        let flux_insp = inspect_safetensors_header_bytes(flux_hdr.to_string().as_bytes()).unwrap();
        assert!(flux_insp.is_lora);
        assert!(!architectures_compatible(&flux_insp.compatible_architectures, Some("qwen_image_edit")));
    }
}
