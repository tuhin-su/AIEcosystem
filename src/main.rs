mod communicator;
mod config;
mod hardware;
mod live_ui;
mod onnx;
mod runtime;
mod security;
mod setup;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use communicator::{ApiState, start_communicator};
use config::{EngineConfig, ModelConfigOverride, ModelProfile, resolve_engine_home};
use hardware::HardwareProfile;
use runtime::ModelSupervisor;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "aieco",
    version,
    about = "Local multi-model inference engine with OpenAI and Ollama-compatible REST APIs"
)]
struct Cli {
    /// Engine home directory containing models/, runtimes/, config/, and data/.
    #[arg(long)]
    home: Option<PathBuf>,

    /// Engine JSON config path (defaults to <home>/config/config.json).
    #[arg(long)]
    config: Option<PathBuf>,

    /// Re-probe the machine's CPU, RAM, and GPU profile.
    #[arg(long)]
    hardware_update: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the background model engine and HTTP API server.
    Serve {
        /// Start the API server without eagerly loading the primary model.
        #[arg(long)]
        no_model_boot: bool,
    },
    /// Show model and API listener configuration.
    Status,
    /// Pretty live inventory of configured models and active/primary states.
    Ls {
        /// Output JSON instead of a pretty table.
        #[arg(long)]
        json: bool,
    },
    /// Pretty live view of running models, processes, RAM, VRAM, and GPU usage.
    Ps {
        /// Refresh live every second until q or Ctrl-C.
        #[arg(short, long)]
        watch: bool,
        /// Output JSON instead of a pretty view.
        #[arg(long)]
        json: bool,
    },
    /// Interactive live-only scrollable monitor of what the system is doing right now (no past history or disk store).
    Debug {
        /// Stream plain live event lines instead of the interactive scrollable terminal UI.
        #[arg(long)]
        no_tui: bool,
    },
    /// Build the pinned patched C++ runtime used by Unlimited OCR 2.
    BuildOcrRuntime {
        /// Optional output directory for the built llama-server and libraries.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Skip building unless an enabled model in config/manifest uses the llama_ocr2 backend.
        #[arg(long)]
        if_needed: bool,
    },
    /// Download and prepare the pinned native ONNX Runtime shared library.
    PrepareOnnxRuntime {
        /// Skip preparation unless an enabled model in config/manifest uses the onnx backend.
        #[arg(long)]
        if_needed: bool,
    },
    /// Write the installed service configuration while preserving user settings.
    PrepareInstall {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        install_home: PathBuf,
    },
    /// Write the per-user systemd service unit for the installed brain.
    WriteServiceUnit {
        #[arg(long)]
        install_home: PathBuf,
        #[arg(long)]
        unit_path: PathBuf,
    },
    /// Export a portable model profile JSON for sharing or re-import.
    ExportModel {
        /// Registered model ID to export.
        model_id: String,
        /// Output JSON path (use '-' for stdout; defaults to <model_id>.profile.json).
        #[arg(long)]
        output: Option<PathBuf>,
        /// Mark this profile as preferred primary on import.
        #[arg(long)]
        set_primary: bool,
    },
    /// Import a model profile JSON or standalone model file (e.g., .gguf/.onnx) into config.json.
    ImportModel {
        /// Path to a *.profile.json or model weight file (.gguf, .onnx, .safetensors).
        source: PathBuf,
        /// Override model ID (defaults to profile id or sanitized filename).
        #[arg(long)]
        id: Option<String>,
        /// Backend (llama, llama_ocr2, stable_diffusion, onnx).
        #[arg(long)]
        backend: Option<String>,
        /// Comma-separated capabilities (e.g. chat,vision,thinking).
        #[arg(long)]
        capabilities: Option<String>,
        /// Recommended context length override.
        #[arg(long)]
        ctx: Option<u32>,
        /// Explicit GPU layers (-1 = all, 0 = CPU).
        #[arg(long)]
        gpu_layers: Option<i32>,
        /// Keep KV cache in system RAM instead of GPU VRAM.
        #[arg(long)]
        kv_in_ram: Option<bool>,
        /// KV cache quantization type on GPU (e.g. q8_0, q4_0, f16).
        #[arg(long)]
        kv_cache_type: Option<String>,
        /// Optional mmproj file path for multimodal vision models.
        #[arg(long)]
        mmproj: Option<PathBuf>,
        /// Optional human-readable purpose summary.
        #[arg(long)]
        purpose: Option<String>,
        /// Copy model weights into <home>/models/imported/<id>/.
        #[arg(long)]
        copy: bool,
        /// Promote imported model as the configured primary model.
        #[arg(long)]
        primary: bool,
    },
    /// Set an enabled chat model as the configured primary model in config.json.
    SetPrimary {
        /// Registered chat model ID.
        model_id: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    security::enforce_master_runtime_identity()?;
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "aiecosystem=info".into()),
        )
        .init();

    let cli = Cli::parse();
    let command = cli.command.unwrap_or(Commands::Serve {
        no_model_boot: false,
    });
    let setup_home = resolve_engine_home(cli.home.as_deref());
    match &command {
        Commands::BuildOcrRuntime { output, if_needed } => {
            if *if_needed
                && !backend_enabled_in_config(&setup_home, cli.config.as_deref(), "llama_ocr2")?
            {
                println!("No enabled OCR model configured; skipping OCR runtime build.");
                return Ok(());
            }
            let output = output
                .clone()
                .unwrap_or_else(|| setup_home.join("runtimes/llama.cpp/llama-ocr2"));
            setup::build_ocr_runtime(&output, &setup_home.join("target/ocr2-runtime")).await?;
            return Ok(());
        }
        Commands::PrepareOnnxRuntime { if_needed } => {
            if *if_needed
                && !backend_enabled_in_config(&setup_home, cli.config.as_deref(), "onnx")?
            {
                println!("No enabled ONNX model configured; skipping ONNX Runtime setup.");
                return Ok(());
            }
            setup::prepare_onnx_runtime(&setup_home).await?;
            return Ok(());
        }
        Commands::PrepareInstall {
            source,
            install_home,
        } => {
            setup::prepare_install(source, install_home)?;
            return Ok(());
        }
        Commands::WriteServiceUnit {
            install_home,
            unit_path,
        } => {
            setup::write_service_unit(install_home, unit_path)?;
            return Ok(());
        }
        _ => {}
    }
    let home = resolve_engine_home(cli.home.as_deref());
    let config_path = resolve_config_path(&home, cli.config.as_deref())?;
    let mut config = EngineConfig::load_existing_or_default(&config_path)?;
    config.resolve_paths(&home);
    match &command {
        Commands::Ls { json } => return live_ui::run_ls(&home, &config, *json).await,
        Commands::Ps { watch, json } => return live_ui::run_ps(&config, *watch, *json).await,
        Commands::Debug { no_tui } => return live_ui::run_debug(&config, *no_tui).await,
        _ => {}
    }
    let mut config = EngineConfig::load_or_init(&config_path)?;
    config.resolve_paths(&home);
    config.ensure_dirs()?;
    let hardware =
        HardwareProfile::load_or_probe(&config.hardware_profile_path, cli.hardware_update)?;
    let supervisor = ModelSupervisor::load(home.clone(), &config, hardware)?;
    let api_token = config.load_or_create_api_token()?;

    match command {
        Commands::Ls { .. } | Commands::Ps { .. } | Commands::Debug { .. } => unreachable!(),
        Commands::Status => {
            let models = supervisor
                .manifest
                .models
                .iter()
                .map(|model| {
                    let path = supervisor.resolve_asset(&model.path);
                    let mmproj = model
                        .mmproj_path
                        .as_ref()
                        .map(|path| supervisor.resolve_asset(path));
                    let vae = model
                        .vae_path
                        .as_ref()
                        .map(|path| supervisor.resolve_asset(path));
                    let encoder_exists = model
                        .encoder_model_id
                        .as_ref()
                        .is_none_or(|id| {
                            supervisor
                                .find_model(id)
                                .is_some_and(|encoder| supervisor.resolve_asset(&encoder.path).is_file())
                        });
                    json!({
                        "id":model.id,
                        "enabled":supervisor.is_model_enabled(model),
                        "available":supervisor.model_is_available(model),
                        "backend":model.backend.as_deref().unwrap_or("llama"),
                        "capabilities":model.capabilities,
                        "path":path,
                        "exists":path.is_file(),
                        "mmproj_exists":mmproj.as_ref().is_none_or(|p| p.is_file()),
                        "vae_exists":vae.as_ref().is_none_or(|p| p.is_file()),
                        "encoder_exists":encoder_exists,
                        "backend_ready":supervisor.runtime_backend_ready(model),
                    })
                })
                .collect::<Vec<_>>();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "service": "aiecosystem-brain",
                    "primary_model": supervisor.primary_model_id(),
                    "single_model_mode": config.single_model_mode,
                    "runtime": supervisor.status(),
                    "api": {
                        "enabled": config.api.enabled,
                        "url": format!("http://{}", config.api.http_bind),
                        "openai_base_url": format!("http://{}/v1", config.api.http_bind),
                        "ollama_base_url": format!("http://{}", config.api.http_bind),
                        "token_file": config.api.token_file,
                    },
                    "models": models,
                }))?
            );
        }
        Commands::Serve { no_model_boot } => {
            if !config.api.enabled {
                tracing::warn!(
                    "HTTP API is disabled in config; the model engine will stay available locally only."
                );
            }
            if !no_model_boot && supervisor.always_load_when_idle {
                let gaming = supervisor.poll_lifecycle_tick();
                if !gaming.active
                    && let Err(error) = supervisor.ensure_gpu_model(&supervisor.primary_model_id())
                {
                    tracing::warn!("Primary model will load on first API request: {error}");
                }
            } else {
                tracing::info!(
                    "On-demand Ollama lifecycle active (always_load_when_idle={}, idle_unload_secs={}s); waiting for requests with zero idle model load.",
                    supervisor.always_load_when_idle,
                    supervisor.idle_unload_secs
                );
            }

            let bind = config.api.http_bind.clone();
            let output_dir = config.data_dir.clone();
            let state = ApiState {
                supervisor: supervisor.clone(),
                token: Arc::from(api_token),
                output_dir,
            };
            let mut server = tokio::spawn(async move {
                if config.api.enabled {
                    start_communicator(state, &bind).await
                } else {
                    std::future::pending::<Result<()>>().await
                }
            });

            let poll_secs = supervisor
                .manifest
                .lifecycle
                .as_ref()
                .and_then(|lifecycle| lifecycle.gaming_poll_interval_secs)
                .unwrap_or(3)
                .max(1);
            let mut gaming_tick = tokio::time::interval(Duration::from_secs(poll_secs));
            tracing::info!("AIEcosystem brain service started for OpenClaw.");

            loop {
                tokio::select! {
                    result = &mut server => {
                        result??;
                        anyhow::bail!("API listener stopped unexpectedly");
                    }
                    _ = shutdown_signal() => break,
                    _ = gaming_tick.tick() => { supervisor.poll_lifecycle_tick(); }
                }
            }
            tracing::info!("AIEcosystem brain service stopping.");
            server.abort();
            supervisor.shutdown_all();
        }
        Commands::BuildOcrRuntime { .. }
        | Commands::PrepareOnnxRuntime { .. }
        | Commands::PrepareInstall { .. }
        | Commands::WriteServiceUnit { .. } => {
            unreachable!("setup commands return before loading the model engine")
        }
        Commands::ExportModel {
            model_id,
            output,
            set_primary,
        } => {
            let profile = supervisor.export_model_profile(&model_id, set_primary)?;
            let target_opt = output.as_deref();
            let rendered = match target_opt.and_then(|p| p.extension()).and_then(|e| e.to_str()) {
                Some(ext) if ext.eq_ignore_ascii_case("md") => format_profile_markdown(&profile)?,
                Some(ext) if ext.eq_ignore_ascii_case("toml") => {
                    format!("{}\n", toml::to_string_pretty(&profile)?)
                }
                _ => format!("{}\n", serde_json::to_string_pretty(&profile)?),
            };
            match target_opt {
                Some(p) if p == Path::new("-") => print!("{rendered}"),
                other => {
                    let target = other
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| PathBuf::from(format!("{model_id}.profile.json")));
                    if let Some(parent) = target.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(&target, rendered)?;
                    println!("Exported model profile '{}' to {}", model_id, target.display());
                }
            }
        }
        Commands::ImportModel {
            source,
            id,
            backend,
            capabilities,
            ctx,
            gpu_layers,
            kv_in_ram,
            kv_cache_type,
            mmproj,
            purpose,
            copy,
            primary,
        } => {
            import_model_command(
                &home,
                &config_path,
                ImportModelOpts {
                    source,
                    id,
                    backend,
                    capabilities,
                    ctx,
                    gpu_layers,
                    kv_in_ram,
                    kv_cache_type,
                    mmproj,
                    purpose,
                    copy,
                    primary,
                },
            )?;
        }
        Commands::SetPrimary { model_id } => {
            let mut raw_cfg = EngineConfig::load_or_init(&config_path)?;
            let mut check_cfg = raw_cfg.clone();
            check_cfg.resolve_paths(&home);
            check_cfg.primary_model = Some(model_id.clone());
            // Validate using ModelSupervisor::load before persisting.
            ModelSupervisor::load(home.clone(), &check_cfg, supervisor.hardware.clone())?;
            raw_cfg.primary_model = Some(model_id.clone());
            raw_cfg.save(&config_path)?;
            println!(
                "Primary model set to '{}' in {}. Restart aiecosystem service if running to reload config.",
                model_id,
                config_path.display()
            );
        }
    }
    Ok(())
}

struct ImportModelOpts {
    source: PathBuf,
    id: Option<String>,
    backend: Option<String>,
    capabilities: Option<String>,
    ctx: Option<u32>,
    gpu_layers: Option<i32>,
    kv_in_ram: Option<bool>,
    kv_cache_type: Option<String>,
    mmproj: Option<PathBuf>,
    purpose: Option<String>,
    copy: bool,
    primary: bool,
}

fn sanitize_model_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches('_').to_string()
}

fn resolve_profile_asset(base: &Path, engine_home: &Path, raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        p
    } else if base.join(&p).exists() {
        base.join(&p)
    } else {
        engine_home.join(p)
    }
}

fn copy_imported_asset(src: &Path, dest_dir: &Path, engine_home: &Path) -> Result<String> {
    std::fs::create_dir_all(dest_dir)?;
    let file_name = src
        .file_name()
        .context("Imported asset path has no filename")?;
    let dest = dest_dir.join(file_name);
    if std::fs::canonicalize(src).ok() != std::fs::canonicalize(&dest).ok() {
        std::fs::copy(src, &dest)
            .with_context(|| format!("Failed to copy {} to {}", src.display(), dest.display()))?;
    }
    Ok(dest
        .strip_prefix(engine_home)
        .map(|rel| rel.display().to_string())
        .unwrap_or_else(|_| dest.display().to_string()))
}

fn file_size_mib(path: &Path) -> Option<f64> {
    let bytes = std::fs::metadata(path).ok()?.len();
    Some((bytes as f64) / (1024.0 * 1024.0))
}

fn format_profile_markdown(profile: &ModelProfile) -> Result<String> {
    let caps = profile
        .capabilities
        .as_deref()
        .map(|c| c.join(", "))
        .unwrap_or_else(|| "chat".to_string());
    let json_body = serde_json::to_string_pretty(profile)?;
    Ok(format!(
        "# Model Profile: {}\n\n- **Backend:** `{}`\n- **Capabilities:** `{caps}`\n- **Path:** `{}`\n- **Context:** `{}`\n\n```json\n{json_body}\n```\n",
        profile.id,
        profile.backend.as_deref().unwrap_or("llama"),
        profile.path,
        profile
            .recommended_ctx
            .map(|c| c.to_string())
            .unwrap_or_else(|| "auto".to_string()),
    ))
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

fn parse_profile_from_file(path: &Path, ext: &str) -> Result<ModelProfile> {
    let raw = std::fs::read_to_string(path)?;
    if ext.eq_ignore_ascii_case("json") {
        return serde_json::from_str::<ModelProfile>(&raw)
            .with_context(|| format!("Invalid model profile JSON in {}", path.display()));
    }
    if ext.eq_ignore_ascii_case("toml") {
        return toml::from_str::<ModelProfile>(&raw)
            .with_context(|| format!("Invalid model profile TOML in {}", path.display()));
    }
    if ext.eq_ignore_ascii_case("md") {
        if let Some(json_block) = extract_fenced_block(&raw, "json") {
            return serde_json::from_str::<ModelProfile>(json_block)
                .with_context(|| format!("Invalid ```json profile block in {}", path.display()));
        }
        if let Some(toml_block) = extract_fenced_block(&raw, "toml") {
            return toml::from_str::<ModelProfile>(toml_block)
                .with_context(|| format!("Invalid ```toml profile block in {}", path.display()));
        }
        bail!(
            "Markdown profile {} must contain a ```json or ```toml ModelProfile block",
            path.display()
        );
    }
    bail!("Unsupported profile extension '.{ext}'");
}

fn import_model_command(home: &Path, config_path: &Path, opts: ImportModelOpts) -> Result<()> {
    if !opts.source.is_file() {
        bail!("Source file not found: {}", opts.source.display());
    }
    let ext = opts
        .source
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_profile = matches!(ext.as_str(), "json" | "toml" | "md");

    let mut profile = if is_profile {
        parse_profile_from_file(&opts.source, &ext)?
    } else {
        let inferred_backend = match ext.as_str() {
            "onnx" => "onnx",
            _ => "llama",
        };
        let stem = opts
            .source
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("imported_model");
        ModelProfile {
            schema_version: 1,
            id: sanitize_model_id(stem),
            backend: Some(inferred_backend.to_string()),
            path: std::fs::canonicalize(&opts.source)?
                .display()
                .to_string(),
            capabilities: Some(if opts.mmproj.is_some() {
                vec!["chat".to_string(), "vision".to_string()]
            } else {
                vec!["chat".to_string()]
            }),
            recommended_ctx: Some(32768),
            ..Default::default()
        }
    };

    if let Some(id) = opts.id {
        profile.id = sanitize_model_id(&id);
    }
    if profile.id.is_empty() {
        bail!("Imported model ID cannot be empty (pass --id)");
    }
    if let Some(backend) = opts.backend {
        profile.backend = Some(backend);
    }
    if let Some(caps) = opts.capabilities {
        let parsed: Vec<String> = caps
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if !parsed.is_empty() {
            profile.capabilities = Some(parsed);
        }
    }
    if let Some(ctx) = opts.ctx {
        profile.recommended_ctx = Some(ctx);
    }
    if let Some(ngl) = opts.gpu_layers {
        profile.gpu_layers = Some(ngl);
    }
    if let Some(kv) = opts.kv_in_ram {
        profile.kv_in_ram = Some(kv);
    }
    if let Some(kv_type) = opts.kv_cache_type {
        profile.kv_cache_type = Some(kv_type);
    }
    if let Some(purpose) = opts.purpose {
        profile.purpose = Some(purpose);
    }
    if let Some(mmproj) = opts.mmproj {
        profile.mmproj_path = Some(std::fs::canonicalize(&mmproj)?.display().to_string());
        let caps = profile.capabilities.get_or_insert_with(|| vec!["chat".to_string()]);
        if !caps.iter().any(|c| c == "vision") {
            caps.push("vision".to_string());
        }
    }

    let source_dir = opts.source.parent().unwrap_or(home);
    let main_src = resolve_profile_asset(source_dir, home, &profile.path);
    if !main_src.is_file() {
        bail!("Model weight file not found: {}", main_src.display());
    }
    let import_dir = home.join("models/imported").join(&profile.id);
    if opts.copy {
        profile.path = copy_imported_asset(&main_src, &import_dir, home)?;
    } else if !Path::new(&profile.path).is_absolute() && !home.join(&profile.path).is_file() {
        profile.path = std::fs::canonicalize(&main_src)?.display().to_string();
    }
    profile.size_mib = file_size_mib(&main_src).or(profile.size_mib);

    if let Some(ref mm_raw) = profile.mmproj_path.clone() {
        let mm_src = resolve_profile_asset(source_dir, home, mm_raw);
        if !mm_src.is_file() {
            bail!("mmproj file not found: {}", mm_src.display());
        }
        profile.mmproj_size_mib = file_size_mib(&mm_src).or(profile.mmproj_size_mib);
        if opts.copy {
            profile.mmproj_path = Some(copy_imported_asset(&mm_src, &import_dir, home)?);
        } else if !Path::new(mm_raw).is_absolute() && !home.join(mm_raw).is_file() {
            profile.mmproj_path = Some(std::fs::canonicalize(&mm_src)?.display().to_string());
        }
    }

    let make_primary = opts.primary || profile.set_as_primary.unwrap_or(false);
    let mut raw_cfg = EngineConfig::load_or_init(config_path)?;
    raw_cfg
        .models
        .insert(profile.id.clone(), ModelConfigOverride::from(&profile));
    if make_primary {
        raw_cfg.primary_model = Some(profile.id.clone());
    }

    let mut check_cfg = raw_cfg.clone();
    check_cfg.resolve_paths(home);
    let hardware = HardwareProfile::load_or_probe(&check_cfg.hardware_profile_path, false)?;
    ModelSupervisor::load(home.to_path_buf(), &check_cfg, hardware)?;

    raw_cfg.save(config_path)?;
    println!(
        "Imported model '{}' into {}{}.",
        profile.id,
        config_path.display(),
        if make_primary { " (set as primary)" } else { "" }
    );
    Ok(())
}

fn resolve_config_path(home: &Path, explicit: Option<&Path>) -> Result<PathBuf> {
    Ok(match explicit {
        Some(path) if path.is_absolute() => path.to_path_buf(),
        Some(path) => std::env::current_dir()?.join(path),
        None => home.join("config/config.json"),
    })
}

fn backend_enabled_in_config(home: &Path, explicit_config: Option<&Path>, backend: &str) -> Result<bool> {
    let config_path = resolve_config_path(home, explicit_config)?;
    let mut config = EngineConfig::load_existing_or_default(&config_path)?;
    config.resolve_paths(home);
    let (manifest, _) = runtime::load_effective_manifest(home, &config)?;
    Ok(manifest
        .models
        .iter()
        .any(|model| model.enabled && model.backend.as_deref().unwrap_or("llama") == backend))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_profile_roundtrip_parses_cleanly() {
        let profile = ModelProfile {
            id: "md_test_model".to_string(),
            path: "models/test.gguf".to_string(),
            recommended_ctx: Some(32768),
            kv_cache_type: Some("q4_0".to_string()),
            set_as_primary: Some(true),
            ..Default::default()
        };
        let md = format_profile_markdown(&profile).unwrap();
        let block = extract_fenced_block(&md, "json").unwrap();
        let decoded: ModelProfile = serde_json::from_str(block).unwrap();
        assert_eq!(decoded.id, "md_test_model");
        assert_eq!(decoded.kv_cache_type.as_deref(), Some("q4_0"));
        assert_eq!(decoded.set_as_primary, Some(true));
    }
}
