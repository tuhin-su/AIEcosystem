use crate::config::{EngineConfig, ModelConfigOverride, ModelProfile};
use crate::hardware::HardwareProfile;
use crate::runtime::ModelSupervisor;
use anyhow::{Context, Result, bail};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
pub struct ScannedModel {
    pub kind: String,
    pub default_id: String,
    pub backend: String,
    pub main_path: PathBuf,
    pub mmproj_path: Option<PathBuf>,
    pub capabilities: Vec<String>,
    pub recommended_ctx: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub size_mib: Option<f64>,
    pub mmproj_size_mib: Option<f64>,
}

pub fn sanitize_model_id(raw: &str) -> String {
    let mut out = String::new();
    let mut last_underscore = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_underscore = false;
        } else if !last_underscore && !out.is_empty() {
            out.push('_');
            last_underscore = true;
        }
    }
    out.trim_matches('_').to_string()
}

pub fn file_size_mib(path: &Path) -> Option<f64> {
    fs::metadata(path)
        .ok()
        .map(|meta| (meta.len() as f64) / (1024.0 * 1024.0))
}

fn dir_size_mib(dir: &Path) -> Option<f64> {
    let mut total: u64 = 0;
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            total += fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        } else if p.is_dir()
            && let Some(sub) = dir_size_mib(&p)
        {
            total += (sub * 1024.0 * 1024.0) as u64;
        }
    }
    Some((total as f64) / (1024.0 * 1024.0))
}

/// Scans a model file or directory and infers its format (GGUF, ONNX, Safetensors, Diffusers, ESRGAN),
/// backend, capabilities, and companion `mmproj` file.
pub fn scan_model_path(target: &Path) -> Result<ScannedModel> {
    if !target.exists() {
        bail!("Path does not exist: {}", target.display());
    }
    let abs = fs::canonicalize(target)?;

    if abs.is_dir() {
        let dir_name = abs
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("imported_model");
        let is_diffusers = abs.join("model_index.json").is_file()
            || (abs.join("unet").is_dir() && abs.join("vae").is_dir());
        if is_diffusers {
            return Ok(ScannedModel {
                kind: "diffusers".to_string(),
                default_id: sanitize_model_id(dir_name),
                backend: "stable_diffusion".to_string(),
                main_path: abs.clone(),
                mmproj_path: None,
                capabilities: vec!["image_generation".to_string()],
                recommended_ctx: Some(0),
                gpu_layers: None,
                size_mib: dir_size_mib(&abs),
                mmproj_size_mib: None,
            });
        }

        // Look for known weight files inside directory
        let mut ggufs = Vec::new();
        let mut other_weights = Vec::new();
        for entry in fs::read_dir(&abs)?.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "gguf" {
                ggufs.push(p);
            } else if matches!(ext.as_str(), "onnx" | "safetensors" | "pth" | "ckpt") {
                other_weights.push(p);
            }
        }
        if !ggufs.is_empty() {
            let mmproj = ggufs
                .iter()
                .find(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().contains("mmproj"))
                })
                .cloned();
            let main = ggufs
                .iter()
                .find(|p| Some(*p) != mmproj.as_ref())
                .cloned()
                .unwrap_or_else(|| ggufs[0].clone());
            let mut scanned = scan_single_file(&main)?;
            if scanned.mmproj_path.is_none()
                && let Some(mm) = mmproj
            {
                scanned.mmproj_size_mib = file_size_mib(&mm);
                scanned.mmproj_path = Some(mm);
                if !scanned.capabilities.iter().any(|c| c == "vision") {
                    scanned.capabilities.push("vision".to_string());
                }
            }
            return Ok(scanned);
        }
        if let Some(first) = other_weights.into_iter().next() {
            return scan_single_file(&first);
        }
        bail!(
            "No supported model files (.gguf, .onnx, .safetensors, .pth, .ckpt, or diffusers model_index.json) found in {}",
            abs.display()
        );
    }

    scan_single_file(&abs)
}

fn scan_single_file(abs_file: &Path) -> Result<ScannedModel> {
    let ext = abs_file
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let stem = abs_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("imported_model");
    let lower = stem.to_ascii_lowercase();

    match ext.as_str() {
        "gguf" => {
            let mut mmproj_path = None;
            let mut mmproj_size_mib = None;
            if let Some(parent) = abs_file.parent()
                && let Ok(entries) = fs::read_dir(parent)
            {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file()
                        && p != abs_file
                        && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                        && p.file_name()
                            .and_then(|s| s.to_str())
                            .is_some_and(|n| n.to_ascii_lowercase().contains("mmproj"))
                    {
                        mmproj_size_mib = file_size_mib(&p);
                        mmproj_path = Some(p);
                        break;
                    }
                }
            }

            let (backend, mut caps, ctx, ngl) = if lower.contains("ocr") {
                (
                    "llama_ocr2",
                    vec!["ocr".to_string(), "vision".to_string()],
                    Some(8192),
                    Some(16),
                )
            } else if lower.contains("embed") || lower.contains("nomic") || lower.contains("bge") {
                (
                    "llama",
                    vec!["embeddings".to_string()],
                    Some(4096),
                    Some(0),
                )
            } else if lower.contains("think") || lower.contains("r1") {
                (
                    "llama",
                    vec!["chat".to_string(), "thinking".to_string()],
                    Some(16384),
                    Some(-1),
                )
            } else {
                ("llama", vec!["chat".to_string()], Some(16384), Some(-1))
            };
            if mmproj_path.is_some() && !caps.iter().any(|c| c == "vision") {
                caps.push("vision".to_string());
            }

            Ok(ScannedModel {
                kind: "gguf".to_string(),
                default_id: sanitize_model_id(stem),
                backend: backend.to_string(),
                main_path: abs_file.to_path_buf(),
                mmproj_path,
                capabilities: caps,
                recommended_ctx: ctx,
                gpu_layers: ngl,
                size_mib: file_size_mib(abs_file),
                mmproj_size_mib,
            })
        }
        "onnx" => {
            let cap = if lower.contains("sam") || lower.contains("seg") {
                "segmentation"
            } else {
                "visual_features"
            };
            Ok(ScannedModel {
                kind: "onnx".to_string(),
                default_id: sanitize_model_id(stem),
                backend: "onnx".to_string(),
                main_path: abs_file.to_path_buf(),
                mmproj_path: None,
                capabilities: vec![cap.to_string()],
                recommended_ctx: Some(0),
                gpu_layers: Some(0),
                size_mib: file_size_mib(abs_file),
                mmproj_size_mib: None,
            })
        }
        "safetensors" | "ckpt" | "pth" => {
            let is_upscale = ext == "pth"
                || lower.contains("esrgan")
                || lower.contains("ultrasharp")
                || lower.contains("upscale");
            let cap = if is_upscale {
                "upscale"
            } else {
                "image_generation"
            };
            Ok(ScannedModel {
                kind: ext,
                default_id: sanitize_model_id(stem),
                backend: "stable_diffusion".to_string(),
                main_path: abs_file.to_path_buf(),
                mmproj_path: None,
                capabilities: vec![cap.to_string()],
                recommended_ctx: Some(0),
                gpu_layers: None,
                size_mib: file_size_mib(abs_file),
                mmproj_size_mib: None,
            })
        }
        _ => bail!(
            "Unsupported model file '{}'. Expected .gguf, .onnx, .safetensors, .pth, .ckpt, or a diffusers directory.",
            abs_file.display()
        ),
    }
}

fn prompt_line(label: &str, default: Option<&str>) -> Result<String> {
    match default {
        Some(d) => print!("{label} [{d}]: "),
        None => print!("{label}: "),
    }
    io::stdout().flush()?;
    let mut buf = String::new();
    io::stdin().read_line(&mut buf)?;
    let trimmed = buf.trim().to_string();
    if trimmed.is_empty()
        && let Some(d) = default
    {
        return Ok(d.to_string());
    }
    Ok(trimmed)
}

fn extract_fenced_block<'a>(raw: &'a str, lang: &str) -> Option<&'a str> {
    let marker = format!("```{lang}");
    let start_idx = raw.find(&marker)?;
    let after_marker = &raw[start_idx + marker.len()..];
    let body_start = after_marker.find('\n').map(|i| i + 1)?;
    let rest = &after_marker[body_start..];
    let end_idx = rest.find("```")?;
    Some(rest[..end_idx].trim())
}

pub fn parse_profile_markdown(path: &Path) -> Result<ModelProfile> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("Failed to read profile markdown '{}'", path.display()))?;
    if let Some(json_block) = extract_fenced_block(&raw, "json") {
        return serde_json::from_str::<ModelProfile>(json_block)
            .with_context(|| format!("Invalid ```json profile block in {}", path.display()));
    }
    if let Some(toml_block) = extract_fenced_block(&raw, "toml") {
        return toml::from_str::<ModelProfile>(toml_block)
            .with_context(|| format!("Invalid ```toml profile block in {}", path.display()));
    }
    // Fallback: parse simple "key: value" lines from markdown
    let mut profile = ModelProfile::default();
    for line in raw.lines() {
        let clean = line.trim().trim_start_matches('-').trim_start_matches('*').trim();
        let Some((k, v)) = clean.split_once(':') else {
            continue;
        };
        let key = k.trim().trim_matches('*').to_ascii_lowercase();
        let val = v.trim();
        if val.is_empty() {
            continue;
        }
        match key.as_str() {
            "id" | "name" => profile.id = sanitize_model_id(val),
            "backend" => profile.backend = Some(val.to_string()),
            "purpose" | "description" => profile.purpose = Some(val.to_string()),
            "capabilities" => {
                profile.capabilities = Some(
                    val.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect(),
                );
            }
            "ctx" | "recommended_ctx" => {
                if let Ok(n) = val.parse::<u32>() {
                    profile.recommended_ctx = Some(n);
                }
            }
            "gpu_layers" | "ngl" => {
                if let Ok(n) = val.parse::<i32>() {
                    profile.gpu_layers = Some(n);
                }
            }
            _ => {}
        }
    }
    Ok(profile)
}

/// Interactive `aieco --register <path>` flow:
/// 1. Scans `<path>` (gguf, onnx, safetensors, diffusers, etc.)
/// 2. Asks model name/ID
/// 3. Asks optional `profile.md` path (or manual typing if empty)
/// 4. Registers in `config/config.json` so all Brain models immediately know about it.
pub fn register_model_interactive(
    home: &Path,
    config_path: &Path,
    target_path: &Path,
) -> Result<()> {
    let scanned = scan_model_path(target_path)?;
    println!(
        "Scanned [{}]: path={}, backend={}, capabilities=[{}], size={:.1} MiB",
        scanned.kind,
        scanned.main_path.display(),
        scanned.backend,
        scanned.capabilities.join(", "),
        scanned.size_mib.unwrap_or(0.0)
    );
    if let Some(ref mm) = scanned.mmproj_path {
        println!("  Detected mmproj: {}", mm.display());
    }

    let name_input = prompt_line("Model name / ID", Some(&scanned.default_id))?;
    let model_id = sanitize_model_id(&name_input);
    if model_id.is_empty() {
        bail!("Model ID cannot be empty");
    }

    let md_input = prompt_line("Profile .md path (leave empty for manual entry)", None)?;
    let mut profile = if !md_input.is_empty() {
        let md_path = PathBuf::from(&md_input);
        let mut parsed = parse_profile_markdown(&md_path)?;
        if parsed.id.is_empty() {
            parsed.id = model_id.clone();
        }
        parsed
    } else {
        let default_purpose = format!("Registered {} model ({})", scanned.kind, model_id);
        let purpose = prompt_line("Purpose", Some(&default_purpose))?;
        let backend = prompt_line("Backend", Some(&scanned.backend))?;
        let caps_default = scanned.capabilities.join(", ");
        let caps_str = prompt_line("Capabilities (comma-separated)", Some(&caps_default))?;
        let caps: Vec<String> = caps_str
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        let ctx_default = scanned.recommended_ctx.unwrap_or(0).to_string();
        let ctx_str = prompt_line("Recommended context (0 for non-LLM)", Some(&ctx_default))?;
        let ngl_default = scanned.gpu_layers.unwrap_or(-1).to_string();
        let ngl_str = prompt_line("GPU layers (-1=all, 0=CPU)", Some(&ngl_default))?;

        ModelProfile {
            schema_version: 1,
            id: model_id.clone(),
            backend: Some(backend),
            path: scanned.main_path.display().to_string(),
            mmproj_path: scanned.mmproj_path.as_ref().map(|p| p.display().to_string()),
            purpose: Some(purpose),
            size_mib: scanned.size_mib,
            mmproj_size_mib: scanned.mmproj_size_mib,
            capabilities: if caps.is_empty() {
                Some(scanned.capabilities.clone())
            } else {
                Some(caps)
            },
            recommended_ctx: ctx_str.parse::<u32>().ok(),
            gpu_layers: ngl_str.parse::<i32>().ok(),
            ..Default::default()
        }
    };

    profile.id = model_id.clone();
    profile.path = scanned.main_path.display().to_string();
    if profile.mmproj_path.is_none() {
        profile.mmproj_path = scanned.mmproj_path.as_ref().map(|p| p.display().to_string());
    }
    if profile.size_mib.is_none() {
        profile.size_mib = scanned.size_mib;
    }
    if profile.mmproj_size_mib.is_none() {
        profile.mmproj_size_mib = scanned.mmproj_size_mib;
    }

    let primary_ans = prompt_line("Set as primary model? (y/N)", Some("N"))?;
    let make_primary = matches!(primary_ans.to_ascii_lowercase().as_str(), "y" | "yes");

    save_registered_profile(home, config_path, &profile, make_primary)?;
    println!(
        "Registered model '{}' into {} (visible to all Brain models).",
        profile.id,
        config_path.display()
    );
    Ok(())
}

pub fn save_registered_profile(
    home: &Path,
    config_path: &Path,
    profile: &ModelProfile,
    make_primary: bool,
) -> Result<()> {
    let mut raw_cfg = EngineConfig::load_or_init(config_path)?;
    raw_cfg
        .models
        .insert(profile.id.clone(), ModelConfigOverride::from(profile));
    if make_primary {
        raw_cfg.primary_model = Some(profile.id.clone());
    }

    let mut check_cfg = raw_cfg.clone();
    check_cfg.resolve_paths(home);
    let hardware = HardwareProfile::load_or_probe(&check_cfg.hardware_profile_path, false)?;
    ModelSupervisor::load(home.to_path_buf(), &check_cfg, hardware)?;
    raw_cfg.save(config_path)?;
    Ok(())
}

/// Exports a registered model (weights + metadata `profile.json`) into a `.xz` archive (`tar -cJf`).
pub fn export_model_xz(
    supervisor: &ModelSupervisor,
    model_id: &str,
    output: Option<&Path>,
    set_primary: bool,
) -> Result<PathBuf> {
    let mut profile = supervisor.export_model_profile(model_id, set_primary)?;
    let target = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(format!("{model_id}.aieco.tar.xz")));
    if !target
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("xz"))
    {
        bail!(
            "Export path '{}' must end with .xz (e.g. {}.aieco.tar.xz)",
            target.display(),
            model_id
        );
    }

    let tmp_root = supervisor.root_dir.join("data/.tmp");
    fs::create_dir_all(&tmp_root)?;
    let stage = tmp_root.join(format!("export-{model_id}-{}", std::process::id()));
    if stage.exists() {
        let _ = fs::remove_dir_all(&stage);
    }
    let weights_dir = stage.join("weights");
    fs::create_dir_all(&weights_dir)?;

    let main_src = supervisor.resolve_asset(&profile.path);
    if !main_src.exists() {
        let _ = fs::remove_dir_all(&stage);
        bail!("Model asset not found: {}", main_src.display());
    }
    let main_name = main_src
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.bin");
    copy_path_recursive(&main_src, &weights_dir.join(main_name))?;
    profile.path = format!("weights/{main_name}");

    if let Some(ref mm_rel) = profile.mmproj_path.clone() {
        let mm_src = supervisor.resolve_asset(mm_rel);
        if mm_src.is_file() {
            let mm_name = mm_src
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("mmproj.bin");
            fs::copy(&mm_src, weights_dir.join(mm_name))?;
            profile.mmproj_path = Some(format!("weights/{mm_name}"));
        }
    }
    if let Some(ref vae_rel) = profile.vae_path.clone() {
        let vae_src = supervisor.resolve_asset(vae_rel);
        if vae_src.is_file() {
            let vae_name = vae_src
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("vae.bin");
            fs::copy(&vae_src, weights_dir.join(vae_name))?;
            profile.vae_path = Some(format!("weights/{vae_name}"));
        }
    }

    fs::write(
        stage.join("profile.json"),
        format!("{}\n", serde_json::to_string_pretty(&profile)?),
    )?;

    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let status = Command::new("tar")
        .env("XZ_OPT", "-T0")
        .arg("-cJf")
        .arg(&target)
        .arg("-C")
        .arg(&stage)
        .arg(".")
        .status()
        .context("Failed to run 'tar -cJf' for .xz export")?;
    let _ = fs::remove_dir_all(&stage);
    if !status.success() {
        bail!("'tar -cJf' exited with {status}");
    }
    Ok(target)
}

/// Imports ONLY `.xz` model bundles (`tar -xJf`) containing both weights and `profile.json`.
pub fn import_model_xz(
    home: &Path,
    config_path: &Path,
    source: &Path,
    id_override: Option<String>,
    make_primary_flag: bool,
) -> Result<ModelProfile> {
    if !source.is_file() {
        bail!("Bundle file not found: {}", source.display());
    }
    if !source
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("xz"))
    {
        bail!(
            "Only .xz model bundles are supported by import-model (got '{}')",
            source.display()
        );
    }

    let tmp_root = home.join("data/.tmp");
    fs::create_dir_all(&tmp_root)?;
    let extract_dir = tmp_root.join(format!(
        "import-{}-{}",
        std::process::id(),
        chrono::Utc::now().timestamp_millis()
    ));
    fs::create_dir_all(&extract_dir)?;

    let status = Command::new("tar")
        .arg("-xJf")
        .arg(source)
        .arg("-C")
        .arg(&extract_dir)
        .status()
        .context("Failed to run 'tar -xJf' for .xz import")?;
    if !status.success() {
        let _ = fs::remove_dir_all(&extract_dir);
        bail!("'tar -xJf' failed with {status}");
    }

    let profile_path = extract_dir.join("profile.json");
    if !profile_path.is_file() {
        let _ = fs::remove_dir_all(&extract_dir);
        bail!("Invalid .xz bundle: missing profile.json");
    }
    let mut profile: ModelProfile = serde_json::from_str(&fs::read_to_string(&profile_path)?)
        .context("Invalid profile.json inside .xz bundle")?;

    if let Some(id) = id_override {
        profile.id = sanitize_model_id(&id);
    }
    if profile.id.is_empty() {
        let _ = fs::remove_dir_all(&extract_dir);
        bail!("Imported model ID cannot be empty");
    }

    let dest_dir = home.join("models/imported").join(&profile.id);
    fs::create_dir_all(&dest_dir)?;

    let src_main = match safe_bundle_join(&extract_dir, &profile.path) {
        Ok(p) => p,
        Err(err) => {
            let _ = fs::remove_dir_all(&extract_dir);
            return Err(err);
        }
    };
    if !src_main.exists() {
        let _ = fs::remove_dir_all(&extract_dir);
        bail!("Bundle missing model weight at '{}'", profile.path);
    }
    let main_name = src_main
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.bin");
    let dst_main = dest_dir.join(main_name);
    copy_path_recursive(&src_main, &dst_main)?;
    profile.path = format!("models/imported/{}/{main_name}", profile.id);

    if let Some(ref mm_rel) = profile.mmproj_path.clone() {
        let src_mm = safe_bundle_join(&extract_dir, mm_rel).inspect_err(|_| {
            let _ = fs::remove_dir_all(&extract_dir);
        })?;
        if src_mm.is_file() {
            let mm_name = src_mm
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("mmproj.bin");
            fs::copy(&src_mm, dest_dir.join(mm_name))?;
            profile.mmproj_path = Some(format!("models/imported/{}/{mm_name}", profile.id));
        }
    }
    if let Some(ref vae_rel) = profile.vae_path.clone() {
        let src_vae = safe_bundle_join(&extract_dir, vae_rel).inspect_err(|_| {
            let _ = fs::remove_dir_all(&extract_dir);
        })?;
        if src_vae.is_file() {
            let vae_name = src_vae
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("vae.bin");
            fs::copy(&src_vae, dest_dir.join(vae_name))?;
            profile.vae_path = Some(format!("models/imported/{}/{vae_name}", profile.id));
        }
    }

    let _ = fs::remove_dir_all(&extract_dir);

    let make_primary = make_primary_flag || profile.set_as_primary.unwrap_or(false);
    save_registered_profile(home, config_path, &profile, make_primary)?;
    Ok(profile)
}

fn safe_bundle_join(bundle_root: &Path, rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel);
    if p.is_absolute()
        || p.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        bail!("Unsafe bundle path '{rel}' rejected (must be relative inside bundle)");
    }
    let joined = bundle_root.join(p);
    if joined.exists() {
        let root_canon = fs::canonicalize(bundle_root)?;
        let joined_canon = fs::canonicalize(&joined)?;
        if !joined_canon.starts_with(&root_canon) {
            bail!("Bundle path '{rel}' escapes archive root");
        }
    }
    Ok(joined)
}

fn copy_path_recursive(src: &Path, dst: &Path) -> Result<()> {
    if src.is_file() {
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(src, dst)?;
        return Ok(());
    }
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let target = dst.join(entry.file_name());
        copy_path_recursive(&entry.path(), &target)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_model_path_detects_gguf_onnx_safetensors_and_diffusers() {
        let base = std::env::temp_dir().join(format!("aieco-scan-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("gguf_dir")).unwrap();
        fs::create_dir_all(base.join("diffusers_dir")).unwrap();

        let gguf = base.join("gguf_dir/Qwen3-VL-4B-Thinking.gguf");
        let mmproj = base.join("gguf_dir/mmproj-Qwen3.gguf");
        fs::write(&gguf, b"gguf").unwrap();
        fs::write(&mmproj, b"mmproj").unwrap();
        let scanned_gguf = scan_model_path(&gguf).unwrap();
        assert_eq!(scanned_gguf.kind, "gguf");
        assert_eq!(scanned_gguf.backend, "llama");
        assert!(scanned_gguf.mmproj_path.is_some());
        assert!(scanned_gguf.capabilities.contains(&"vision".to_string()));
        assert!(scanned_gguf.capabilities.contains(&"thinking".to_string()));

        let onnx = base.join("cpsam_seg.onnx");
        fs::write(&onnx, b"onnx").unwrap();
        let scanned_onnx = scan_model_path(&onnx).unwrap();
        assert_eq!(scanned_onnx.backend, "onnx");
        assert_eq!(scanned_onnx.capabilities, vec!["segmentation"]);

        let st = base.join("flux_klein.safetensors");
        fs::write(&st, b"st").unwrap();
        let scanned_st = scan_model_path(&st).unwrap();
        assert_eq!(scanned_st.backend, "stable_diffusion");
        assert_eq!(scanned_st.capabilities, vec!["image_generation"]);

        fs::write(base.join("diffusers_dir/model_index.json"), b"{}").unwrap();
        let scanned_diff = scan_model_path(&base.join("diffusers_dir")).unwrap();
        assert_eq!(scanned_diff.kind, "diffusers");
        assert_eq!(scanned_diff.backend, "stable_diffusion");
        assert_eq!(scanned_diff.capabilities, vec!["image_generation"]);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn xz_export_and_import_roundtrip_and_rejects_non_xz() {
        let base = std::env::temp_dir().join(format!("aieco-xz-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src_home = base.join("src_home");
        let dst_home = base.join("dst_home");
        fs::create_dir_all(src_home.join("runtimes/llama.cpp/llama-b13171")).unwrap();
        fs::create_dir_all(src_home.join("models")).unwrap();
        fs::create_dir_all(dst_home.join("runtimes/llama.cpp/llama-b13171")).unwrap();
        fs::create_dir_all(dst_home.join("models")).unwrap();
        fs::write(src_home.join("runtimes/llama.cpp/llama-b13171/llama-server"), b"").unwrap();
        fs::write(dst_home.join("runtimes/llama.cpp/llama-b13171/llama-server"), b"").unwrap();
        fs::write(src_home.join("models/primary.gguf"), b"weights-123").unwrap();
        fs::write(dst_home.join("models/base.gguf"), b"base").unwrap();

        let manifest = r#"
[[models]]
id = "primary"
path = "models/primary.gguf"
capabilities = ["chat"]
"#;
        fs::write(src_home.join("models/manifest.toml"), manifest).unwrap();
        fs::write(
            dst_home.join("models/manifest.toml"),
            r#"
[[models]]
id = "base"
path = "models/base.gguf"
capabilities = ["chat"]
"#,
        )
        .unwrap();

        let sup = ModelSupervisor::load(
            src_home.clone(),
            &EngineConfig::default(),
            HardwareProfile::probe_system(),
        )
        .unwrap();

        let xz_path = base.join("primary.aieco.tar.xz");
        export_model_xz(&sup, "primary", Some(&xz_path), false).unwrap();
        assert!(xz_path.is_file());

        // Non-.xz must be rejected
        let bad_path = base.join("not_xz.json");
        fs::write(&bad_path, b"{}").unwrap();
        assert!(
            import_model_xz(&dst_home, &dst_home.join("config/config.json"), &bad_path, None, false)
                .is_err()
        );

        let dst_cfg = dst_home.join("config/config.json");
        let imported =
            import_model_xz(&dst_home, &dst_cfg, &xz_path, Some("my_imported".into()), false)
                .unwrap();
        assert_eq!(imported.id, "my_imported");
        assert!(dst_home.join(&imported.path).is_file());

        // Path traversal guard rejects absolute or parent-dir paths.
        assert!(safe_bundle_join(&base, "../../etc/passwd").is_err());
        assert!(safe_bundle_join(&base, "/etc/passwd").is_err());
        assert!(safe_bundle_join(&base, "weights/ok.gguf").is_ok());

        let _ = fs::remove_dir_all(&base);
    }
}
