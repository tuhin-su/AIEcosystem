use crate::config::{
    EngineConfig, ExternalProviderConfig, ExternalProviderKind, ModelConfigOverride, ModelProfile,
    RegisteredLora, SecretStore,
};
use crate::hardware::HardwareProfile;
use crate::runtime::{ExternalProviderClient, ModelSupervisor};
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
    pub compatible_architectures: Vec<String>,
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
                compatible_architectures: Vec::new(),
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
                compatible_architectures: Vec::new(),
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
                compatible_architectures: Vec::new(),
            })
        }
        "safetensors" | "ckpt" | "pth" => {
            if ext == "safetensors"
                && let Ok(insp) = crate::hf_minmap::inspect_local_safetensors_lora(abs_file)
                && insp.is_lora
            {
                return Ok(ScannedModel {
                    kind: "lora".to_string(),
                    default_id: stem.to_string(),
                    backend: "stable_diffusion".to_string(),
                    main_path: abs_file.to_path_buf(),
                    mmproj_path: None,
                    capabilities: vec!["lora".to_string()],
                    recommended_ctx: Some(0),
                    gpu_layers: None,
                    size_mib: file_size_mib(abs_file),
                    mmproj_size_mib: None,
                    compatible_architectures: insp.compatible_architectures,
                });
            }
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
                compatible_architectures: Vec::new(),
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
    if scanned.kind == "lora" {
        println!(
            "  Detected LoRA adapter; compatible architectures: [{}]",
            if scanned.compatible_architectures.is_empty() {
                "unknown".to_string()
            } else {
                scanned.compatible_architectures.join(", ")
            }
        );
        let default_lora_name = scanned
            .main_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("imported_lora");
        let id_input = prompt_line("LoRA name / ID", Some(default_lora_name))?;
        let purpose = prompt_line("Purpose (optional)", None)?;
        let force_ans = prompt_line("Allow even if unsupported by current image models? (y/N)", Some("N"))?;
        let force = matches!(force_ans.to_ascii_lowercase().as_str(), "y" | "yes");
        let reg = import_lora_file(
            home,
            config_path,
            &scanned.main_path,
            (!id_input.trim().is_empty()).then_some(id_input.trim()),
            (!purpose.trim().is_empty()).then_some(purpose.trim()),
            force,
        )?;
        println!(
            "Imported shared LoRA '{}' -> {} (compatible models: [{}], shared={}).",
            reg.id,
            reg.path,
            reg.compatible_models.join(", "),
            reg.shared
        );
        return Ok(());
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

pub fn import_lora_file(
    home: &Path,
    config_path: &Path,
    source: &Path,
    id: Option<&str>,
    purpose: Option<&str>,
    force: bool,
) -> Result<RegisteredLora> {
    if !source.is_file() {
        bail!("LoRA source file does not exist: {}", source.display());
    }
    let abs = fs::canonicalize(source)?;
    let ext = abs
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("safetensors")
        .to_ascii_lowercase();
    if ext != "safetensors" {
        bail!("Only .safetensors LoRA imports are currently inspectable for shared architecture verification (got .{ext})");
    }
    let insp = crate::hf_minmap::inspect_local_safetensors_lora(&abs)?;
    if !insp.is_lora && !force {
        bail!(
            "File '{}' does not contain LoRA tensor keys (.lora_A / .lora_B / lora_unet / .alpha). Pass --force to import anyway.",
            abs.display()
        );
    }
    let raw_stem = id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| abs.file_stem().and_then(|s| s.to_str()))
        .unwrap_or("imported_lora");
    if raw_stem.contains('/') || raw_stem.contains('\\') || raw_stem.contains("..") {
        bail!("Invalid LoRA id '{raw_stem}'");
    }
    let matching_models = crate::hf_minmap::matching_image_models_for_lora(
        home,
        config_path,
        &insp.compatible_architectures,
        &[],
    )?;
    if matching_models.is_empty() && !force {
        bail!(
            "LoRA '{raw_stem}' targets architectures [{}], which is NOT supported by any enabled image model on this system. Pass --force to import anyway.",
            if insp.compatible_architectures.is_empty() {
                "unknown".to_string()
            } else {
                insp.compatible_architectures.join(", ")
            }
        );
    }

    let rel_dest = format!("models/utils/image_gen/loras/{raw_stem}.{ext}");
    let dest = home.join(&rel_dest);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let same_dest = dest.is_file()
        && fs::canonicalize(&dest).is_ok_and(|canon| canon == abs);
    if !same_dest {
        fs::copy(&abs, &dest)?;
    }
    let size_mib = file_size_mib(&dest);
    let reg = RegisteredLora {
        id: raw_stem.to_string(),
        path: rel_dest,
        compatible_architectures: insp.compatible_architectures,
        compatible_models: matching_models.clone(),
        hf_repo: insp.source_repo,
        purpose: purpose.map(str::to_string),
        trigger: insp.trigger,
        capabilities: vec!["lora".to_string()],
        shared: true,
        size_mib,
    };
    crate::hf_minmap::save_registered_lora(config_path, reg.clone())?;
    Ok(reg)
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

    let is_external = profile.backend.as_deref() == Some("external");
    profile.secret_ref = None;

    let tmp_root = supervisor.root_dir.join("data/.tmp");
    fs::create_dir_all(&tmp_root)?;
    let stage = tmp_root.join(format!("export-{model_id}-{}", std::process::id()));
    if stage.exists() {
        let _ = fs::remove_dir_all(&stage);
    }
    fs::create_dir_all(&stage)?;

    if !is_external {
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
        if let Some(ref clip_rel) = profile.clip_l_path.clone() {
            let clip_src = supervisor.resolve_asset(clip_rel);
            if clip_src.is_file() {
                let clip_name = clip_src
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("clip_l.safetensors");
                fs::copy(&clip_src, weights_dir.join(clip_name))?;
                profile.clip_l_path = Some(format!("weights/{clip_name}"));
            }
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

    if profile.backend.as_deref() == Some("external") {
        profile.secret_ref = None;
        let _ = fs::remove_dir_all(&extract_dir);
        let make_primary = make_primary_flag || profile.set_as_primary.unwrap_or(false);
        save_registered_profile(home, config_path, &profile, make_primary)?;
        return Ok(profile);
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
    if let Some(ref clip_rel) = profile.clip_l_path.clone() {
        let src_clip = safe_bundle_join(&extract_dir, clip_rel).inspect_err(|_| {
            let _ = fs::remove_dir_all(&extract_dir);
        })?;
        if src_clip.is_file() {
            let clip_name = src_clip
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("clip_l.safetensors");
            fs::copy(&src_clip, dest_dir.join(clip_name))?;
            profile.clip_l_path = Some(format!("models/imported/{}/{clip_name}", profile.id));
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

#[derive(Debug, Clone)]
pub struct ExternalRegistrationInput {
    pub provider: String,
    pub remote_model: String,
    pub model_id: Option<String>,
    pub api_key: Option<String>,
    pub api_key_env: Option<String>,
    pub base_url: Option<String>,
    pub purpose: Option<String>,
    pub capabilities: Option<Vec<String>>,
    pub recommended_ctx: Option<u32>,
    pub set_as_primary: bool,
}

pub fn register_external_model(
    home: &Path,
    config_path: &Path,
    input: ExternalRegistrationInput,
) -> Result<ModelProfile> {
    let mut raw_cfg = EngineConfig::load_or_init(config_path)?;
    let mut resolved_cfg = raw_cfg.clone();
    resolved_cfg.resolve_paths(home);
    resolved_cfg.ensure_dirs()?;

    let raw_prov = input.provider.trim();
    let clean_base = input
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let existing_kind = raw_cfg.external_providers.get(raw_prov).map(|p| p.kind);
    let kind = existing_kind
        .or_else(|| ExternalProviderKind::from_str_name(raw_prov))
        .or_else(|| clean_base.as_ref().map(|_| ExternalProviderKind::CustomOpenAi))
        .with_context(|| {
            format!(
                "Unknown external provider '{raw_prov}'. Pass --base-url for any custom OpenAI-compatible provider, or use a preset: {}",
                ExternalProviderKind::all_presets()
                    .iter()
                    .map(ExternalProviderKind::canonical_name)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    let prov_key = if raw_cfg.external_providers.contains_key(raw_prov)
        || ExternalProviderKind::from_str_name(raw_prov).is_none()
    {
        sanitize_model_id(raw_prov)
    } else {
        kind.canonical_name().to_string()
    };

    let remote_model = input.remote_model.trim();
    if remote_model.is_empty() {
        bail!("Remote model identifier cannot be empty");
    }

    let suggested_id = sanitize_model_id(&format!("{prov_key}_{remote_model}"));
    let model_id = input
        .model_id
        .as_deref()
        .map(sanitize_model_id)
        .filter(|s| !s.is_empty())
        .unwrap_or(suggested_id);
    if model_id.is_empty() {
        bail!("Model ID cannot be empty");
    }

    let custom_default_env = format!("{}_API_KEY", prov_key.to_ascii_uppercase());
    let api_key_env = input
        .api_key_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            if ExternalProviderKind::from_str_name(raw_prov).is_some() {
                Some(kind.default_env_var().to_string())
            } else {
                Some(custom_default_env)
            }
        });

    let mut secret_ref = raw_cfg
        .external_providers
        .get(&prov_key)
        .and_then(|p| p.secret_ref.clone())
        .or_else(|| Some(format!("provider:{prov_key}")));

    if let Some(raw_key) = input
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let ref_key = format!("provider:{prov_key}");
        let mut store = SecretStore::load(&resolved_cfg.secrets_file)?;
        store.set(&ref_key, raw_key);
        store.save(&resolved_cfg.secrets_file)?;
        secret_ref = Some(ref_key);
    }

    raw_cfg
        .external_providers
        .entry(prov_key.clone())
        .or_insert_with(|| ExternalProviderConfig {
            kind,
            base_url: clean_base.clone(),
            api_key_env: api_key_env.clone(),
            secret_ref: secret_ref.clone(),
            ..Default::default()
        });

    let caps = input
        .capabilities
        .filter(|c| !c.is_empty())
        .unwrap_or_else(|| {
            if remote_model.to_ascii_lowercase().contains("embed") {
                vec!["embeddings".to_string()]
            } else {
                vec!["chat".to_string()]
            }
        });
    let purpose = input
        .purpose
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{} external model ({})", kind.display_name(), remote_model));

    let profile = ModelProfile {
        schema_version: 1,
        id: model_id.clone(),
        backend: Some("external".to_string()),
        provider: Some(prov_key.clone()),
        remote_model: Some(remote_model.to_string()),
        base_url: clean_base,
        api_key_env,
        secret_ref,
        path: format!("external://{prov_key}/{remote_model}"),
        purpose: Some(purpose),
        tier: Some("external".to_string()),
        capabilities: Some(caps),
        recommended_ctx: input.recommended_ctx.or(Some(32768)),
        set_as_primary: input.set_as_primary.then_some(true),
        ..Default::default()
    };

    raw_cfg
        .models
        .insert(model_id.clone(), ModelConfigOverride::from(&profile));
    raw_cfg.disabled_models.retain(|m| m != &model_id);
    if input.set_as_primary {
        raw_cfg.primary_model = Some(model_id);
    }

    let mut check_cfg = raw_cfg.clone();
    check_cfg.resolve_paths(home);
    let hardware = HardwareProfile::load_or_probe(&check_cfg.hardware_profile_path, false)?;
    ModelSupervisor::load(home.to_path_buf(), &check_cfg, hardware)?;
    raw_cfg.save(config_path)?;
    Ok(profile)
}

pub async fn register_external_interactive(
    home: &Path,
    config_path: &Path,
    hint: Option<&str>,
) -> Result<()> {
    let presets = ExternalProviderKind::all_presets();
    let (hint_prov, hint_model) = match hint.map(str::trim).filter(|s| !s.is_empty()) {
        Some("external") | None => (None, None),
        Some(raw) => {
            if let Some((left, right)) = raw.split_once(':')
                && ExternalProviderKind::from_str_name(left).is_some()
            {
                (
                    ExternalProviderKind::from_str_name(left),
                    (!right.trim().is_empty()).then(|| right.trim().to_string()),
                )
            } else {
                (ExternalProviderKind::from_str_name(raw), None)
            }
        }
    };

    let kind = if let Some(k) = hint_prov {
        k
    } else {
        println!("Select external model provider:");
        for (idx, preset) in presets.iter().enumerate() {
            println!(
                "  {}) {} ({}, default env: {})",
                idx + 1,
                preset.display_name(),
                preset.canonical_name(),
                preset.default_env_var()
            );
        }
        let sel = prompt_line("Provider number or name", Some("nvidia"))?;
        if let Ok(num) = sel.parse::<usize>()
            && (1..=presets.len()).contains(&num)
        {
            presets[num - 1]
        } else {
            ExternalProviderKind::from_str_name(&sel)
                .with_context(|| format!("Unknown provider selection '{sel}'"))?
        }
    };

    let mut cfg = EngineConfig::load_or_init(config_path)?;
    cfg.resolve_paths(home);
    let base_url = prompt_line("Base URL", Some(kind.default_base_url()))?;
    let env_name = prompt_line("API key environment variable", Some(kind.default_env_var()))?;
    let store = SecretStore::load(&cfg.secrets_file).unwrap_or_default();
    let existing = store.resolve_api_key(
        "",
        kind.canonical_name(),
        Some(&env_name),
        None,
        kind.default_env_var(),
    );
    let key_prompt = if let Some((_, source)) = existing.as_ref() {
        format!("API key [already set via {source}; Enter to keep or paste to update in secrets.json]")
    } else {
        "Paste API key (saved with 0600 in config/secrets.json; leave empty if using env var)"
            .to_string()
    };
    let pasted_key = prompt_line(&key_prompt, None)?;
    let effective_key = if !pasted_key.is_empty() {
        Some(pasted_key.clone())
    } else {
        existing.map(|(val, _)| val)
    };

    let remote_model = if let Some(preset_model) = hint_model {
        prompt_line("Remote model ID", Some(&preset_model))?
    } else {
        let mut discovered = Vec::new();
        if let Some(ref k) = effective_key {
            let fetch = prompt_line("Fetch available models from provider now? (Y/n)", Some("Y"))?;
            if !matches!(fetch.to_ascii_lowercase().as_str(), "n" | "no") {
                match ExternalProviderClient::list_remote_models(kind, Some(&base_url), k).await {
                    Ok(list) => discovered = list,
                    Err(err) => println!("  Model discovery skipped ({err})"),
                }
            }
        }
        if !discovered.is_empty() {
            let show_n = discovered.len().min(20);
            println!("Available {} models (showing {show_n}/{}):", kind.display_name(), discovered.len());
            for (i, item) in discovered.iter().take(show_n).enumerate() {
                println!("  {}) {item}", i + 1);
            }
            let choice = prompt_line("Pick number or type remote model ID", Some(&discovered[0]))?;
            if let Ok(idx) = choice.parse::<usize>()
                && (1..=show_n).contains(&idx)
            {
                discovered[idx - 1].clone()
            } else {
                choice
            }
        } else {
            prompt_line("Remote model ID (e.g. gpt-4o, claude-3-7-sonnet-latest)", None)?
        }
    };

    let default_alias = sanitize_model_id(&format!("{}_{}", kind.canonical_name(), remote_model));
    let model_id = sanitize_model_id(&prompt_line("Local Brain alias / model ID", Some(&default_alias))?);
    let purpose = prompt_line(
        "Purpose",
        Some(&format!("{} external specialist ({})", kind.display_name(), remote_model)),
    )?;
    let default_caps = if remote_model.to_ascii_lowercase().contains("embed") {
        "embeddings"
    } else {
        "chat"
    };
    let caps_str = prompt_line("Capabilities (comma-separated, e.g. chat,vision,thinking,embeddings)", Some(default_caps))?;
    let caps: Vec<String> = caps_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let ctx_str = prompt_line("Recommended context window", Some("32768"))?;
    let primary_ans = prompt_line("Set as primary model? (y/N)", Some("N"))?;

    let profile = register_external_model(
        home,
        config_path,
        ExternalRegistrationInput {
            provider: kind.canonical_name().to_string(),
            remote_model,
            model_id: Some(model_id),
            api_key: (!pasted_key.is_empty()).then_some(pasted_key),
            api_key_env: Some(env_name),
            base_url: Some(base_url),
            purpose: Some(purpose),
            capabilities: Some(caps),
            recommended_ctx: ctx_str.parse::<u32>().ok(),
            set_as_primary: matches!(primary_ans.to_ascii_lowercase().as_str(), "y" | "yes"),
        },
    )?;
    println!(
        "Registered external Brain component '{}' ({}:{}) into {}.",
        profile.id,
        profile.provider.as_deref().unwrap_or("external"),
        profile.remote_model.as_deref().unwrap_or(""),
        config_path.display()
    );
    Ok(())
}

pub fn list_external_models(home: &Path, config_path: &Path, as_json: bool) -> Result<()> {
    let mut cfg = EngineConfig::load_existing_or_default(config_path)?;
    cfg.resolve_paths(home);
    let hardware = HardwareProfile::load_or_probe(&cfg.hardware_profile_path, false)?;
    let supervisor = ModelSupervisor::load(home.to_path_buf(), &cfg, hardware)?;
    let store = SecretStore::load(&cfg.secrets_file).unwrap_or_default();

    let mut rows = Vec::new();
    for m in &supervisor.manifest.models {
        if !m.is_external() {
            continue;
        }
        let kind = supervisor.resolve_external_kind(m);
        let key_status = store
            .resolve_api_key(
                &m.id,
                m.provider.as_deref().unwrap_or(kind.canonical_name()),
                m.api_key_env.as_deref(),
                m.secret_ref.as_deref(),
                kind.default_env_var(),
            )
            .map(|(_, src)| format!("ready ({src})"))
            .unwrap_or_else(|| "missing".to_string());
        rows.push(serde_json::json!({
            "id": m.id,
            "enabled": supervisor.is_model_enabled(m),
            "provider": m.provider,
            "remote_model": m.remote_model,
            "base_url": m.base_url.as_deref().unwrap_or(kind.default_base_url()),
            "credentials": key_status,
            "capabilities": m.capabilities,
        }));
    }

    if as_json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    if rows.is_empty() {
        println!("No external provider models registered yet. Use 'aieco external add <provider>' or 'aieco --register external'.");
        return Ok(());
    }
    println!("{:<24} {:<12} {:<32} {}", "ID", "PROVIDER", "REMOTE_MODEL", "CREDENTIALS");
    for r in &rows {
        println!(
            "{:<24} {:<12} {:<32} {}",
            r["id"].as_str().unwrap_or(""),
            r["provider"].as_str().unwrap_or(""),
            r["remote_model"].as_str().unwrap_or(""),
            r["credentials"].as_str().unwrap_or(""),
        );
    }
    Ok(())
}

pub async fn test_external_model(home: &Path, config_path: &Path, model_id: &str) -> Result<()> {
    let mut cfg = EngineConfig::load_existing_or_default(config_path)?;
    cfg.resolve_paths(home);
    let hardware = HardwareProfile::load_or_probe(&cfg.hardware_profile_path, false)?;
    let supervisor = ModelSupervisor::load(home.to_path_buf(), &cfg, hardware)?;
    let model = supervisor
        .find_model(model_id)
        .with_context(|| format!("Model '{model_id}' not found or disabled"))?
        .clone();
    if !model.is_external() {
        bail!("Model '{model_id}' is not an external provider model");
    }
    let spec = supervisor.resolve_external_spec(&model)?;
    println!(
        "Testing external Brain component '{}' -> {} ({})...",
        model.id, spec.provider_name, spec.remote_model
    );
    let resp = supervisor
        .openai_chat_completions(
            &model.id,
            serde_json::json!({
                "model": model.id,
                "messages": [{"role": "user", "content": "Reply with OK"}],
                "max_tokens": 16,
                "temperature": 0.0,
                "internal_brain": false
            }),
        )
        .await?;
    match resp {
        crate::runtime::OpenAiChatResponse::Json(body) => {
            let text = body
                .pointer("/choices/0/message/content")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim();
            println!("Success: {text}");
            Ok(())
        }
        crate::runtime::OpenAiChatResponse::UpstreamError { status, body } => {
            bail!("Upstream error ({status}): {body}");
        }
        crate::runtime::OpenAiChatResponse::Stream { .. }
        | crate::runtime::OpenAiChatResponse::SseChannel { .. } => Ok(()),
    }
}

pub fn remove_external_model(config_path: &Path, model_id: &str) -> Result<()> {
    let mut raw_cfg = EngineConfig::load_existing_or_default(config_path)?;
    let removed = raw_cfg.models.remove(model_id);
    if removed.is_none() {
        bail!("External model override '{model_id}' not found in {}", config_path.display());
    }
    if raw_cfg.primary_model.as_deref() == Some(model_id) {
        raw_cfg.primary_model = None;
    }
    raw_cfg.disabled_models.retain(|m| m != model_id);
    raw_cfg.save(config_path)?;
    println!("Removed external model '{model_id}' from {}.", config_path.display());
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

    #[test]
    fn register_external_stores_secret_in_0600_file_and_keeps_config_and_xz_clean() {
        let base = std::env::temp_dir().join(format!("aieco-ext-reg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("runtimes/llama.cpp/llama-b13171")).unwrap();
        fs::create_dir_all(base.join("models")).unwrap();
        fs::write(base.join("runtimes/llama.cpp/llama-b13171/llama-server"), b"").unwrap();
        fs::write(base.join("models/local.gguf"), b"weights").unwrap();
        fs::write(
            base.join("models/manifest.toml"),
            "[[models]]\nid = \"local\"\npath = \"models/local.gguf\"\ncapabilities = [\"chat\"]\n",
        )
        .unwrap();

        let cfg_path = base.join("config/config.json");
        let prof = register_external_model(
            &base,
            &cfg_path,
            ExternalRegistrationInput {
                provider: "openrouter".into(),
                remote_model: "anthropic/claude-3.7-sonnet".into(),
                model_id: Some("or_claude".into()),
                api_key: Some("sk-or-super-secret-value".into()),
                api_key_env: None,
                base_url: None,
                purpose: Some("Remote deep synthesis".into()),
                capabilities: Some(vec!["chat".into(), "vision".into()]),
                recommended_ctx: Some(200000),
                set_as_primary: false,
            },
        )
        .unwrap();
        assert_eq!(prof.id, "or_claude");
        let cfg_raw = fs::read_to_string(&cfg_path).unwrap();
        assert!(!cfg_raw.contains("sk-or-super-secret-value"));

        let secrets_path = base.join("config/secrets.json");
        assert!(secrets_path.is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&secrets_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let mut cfg = EngineConfig::load_existing_or_default(&cfg_path).unwrap();
        cfg.resolve_paths(&base);
        let sup = ModelSupervisor::load(base.clone(), &cfg, HardwareProfile::probe_system()).unwrap();
        assert!(sup.find_available_model("or_claude").is_some());

        let xz_path = base.join("or_claude.aieco.tar.xz");
        export_model_xz(&sup, "or_claude", Some(&xz_path), false).unwrap();
        let tar_out = Command::new("tar")
            .args(["-xJf", xz_path.to_str().unwrap(), "-O", "./profile.json"])
            .output()
            .unwrap();
        let prof_str = String::from_utf8_lossy(&tar_out.stdout);
        assert!(!prof_str.contains("sk-or-super-secret-value"));
        assert!(!prof_str.contains("secret_ref"));

        let _ = fs::remove_dir_all(&base);
    }
}
