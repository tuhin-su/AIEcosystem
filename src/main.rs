use aiecosystem::{
    communicator::{ApiState, start_communicator},
    completions, config_tui,
    config::{EngineConfig, resolve_engine_home},
    hardware::HardwareProfile,
    live_ui, model_package,
    runtime::{self, ModelSupervisor},
    security, setup,
};
#[cfg(test)]
use aiecosystem::config::ModelProfile;

use anyhow::Result;
use clap::{Parser, Subcommand};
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

    /// Scan a model file or directory and interactively register it into config.json.
    #[arg(long)]
    register: Option<PathBuf>,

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
    /// Export a portable .xz model bundle (weights + metadata) for sharing or re-import.
    ExportModel {
        /// Registered model ID to export.
        model_id: String,
        /// Output .xz archive path (defaults to <model_id>.aieco.tar.xz).
        #[arg(long)]
        output: Option<PathBuf>,
        /// Mark this profile as preferred primary on import.
        #[arg(long)]
        set_primary: bool,
    },
    /// Import a .xz model bundle (weights + metadata) into config.json.
    ImportModel {
        /// Path to a .xz model bundle exported by export-model.
        source: PathBuf,
        /// Override model ID (defaults to profile id).
        #[arg(long)]
        id: Option<String>,
        /// Promote imported model as the configured primary model.
        #[arg(long)]
        primary: bool,
    },
    /// Set an enabled chat model as the configured primary model in config.json.
    SetPrimary {
        /// Registered chat model ID.
        model_id: String,
    },
    /// Interactive TUI to enable or disable Brain, API, and runtime boolean config flags.
    Config,
    /// Enable a config flag (or open TUI if no key is given; supports 'all', 'brain.all', 'api.all', 'model:<id>').
    Enable {
        /// Config key to set to true (e.g. brain.ocr, api.enabled, all).
        key: Option<String>,
    },
    /// Disable a config flag (or open TUI if no key is given; supports 'all', 'brain.all', 'api.all', 'model:<id>').
    Disable {
        /// Config key to set to false (e.g. api.enabled, brain.image_generation, all).
        key: Option<String>,
    },
    /// Generate or install shell autocompletions (bash, zsh, install) for double-Tab support.
    Completions {
        /// Target shell or action: bash, zsh, or install.
        #[arg(default_value = "bash")]
        shell: String,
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
        Commands::BuildOcrRuntime { .. }
        | Commands::PrepareOnnxRuntime { .. }
        | Commands::PrepareInstall { .. }
        | Commands::WriteServiceUnit { .. } => {
            let forward: Vec<String> = std::env::args().skip(1).collect();
            try_exec_sibling_binary("aieco-setup", &forward);
        }
        _ => {}
    }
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
    if let Some(ref reg_path) = cli.register {
        return model_package::register_model_interactive(&home, &config_path, reg_path);
    }
    let mut config = EngineConfig::load_existing_or_default(&config_path)?;
    config.resolve_paths(&home);
    match &command {
        Commands::Ls { json } => return live_ui::run_ls(&home, &config, *json).await,
        Commands::Ps { watch, json } => return live_ui::run_ps(&config, *watch, *json).await,
        Commands::Debug { no_tui } => return live_ui::run_debug(&config, *no_tui).await,
        Commands::Config => return config_tui::run_config_tui(&config_path),
        Commands::Enable { key: None } | Commands::Disable { key: None } => {
            return config_tui::run_config_tui(&config_path);
        }
        Commands::Enable { key: Some(k) } => {
            let mut raw_cfg = EngineConfig::load_or_init(&config_path)?;
            let changed = config_tui::set_config_flag(&mut raw_cfg, k, true)?;
            raw_cfg.save(&config_path)?;
            println!("Enabled in {}: {}", config_path.display(), changed.join(", "));
            return Ok(());
        }
        Commands::Disable { key: Some(k) } => {
            let mut raw_cfg = EngineConfig::load_or_init(&config_path)?;
            let changed = config_tui::set_config_flag(&mut raw_cfg, k, false)?;
            raw_cfg.save(&config_path)?;
            println!("Disabled in {}: {}", config_path.display(), changed.join(", "));
            return Ok(());
        }
        Commands::Completions { shell } => {
            match shell.to_ascii_lowercase().as_str() {
                "bash" => print!("{}", completions::generate_bash_completion()),
                "zsh" => print!("{}", completions::generate_zsh_completion()),
                "install" => {
                    let path = completions::install_bash_completion()?;
                    println!(
                        "Installed bash completion to {} (open a new shell or run 'source {}' for double-Tab completion).",
                        path.display(),
                        path.display()
                    );
                }
                other => anyhow::bail!("Unsupported shell '{other}'. Use: bash, zsh, or install"),
            }
            return Ok(());
        }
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
        Commands::Ls { .. }
        | Commands::Ps { .. }
        | Commands::Debug { .. }
        | Commands::Config
        | Commands::Enable { .. }
        | Commands::Disable { .. }
        | Commands::Completions { .. } => unreachable!(),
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
                    "brain": config.brain,
                    "api": {
                        "enabled": config.api.enabled,
                        "openai_enabled": config.api.openai_enabled,
                        "ollama_enabled": config.api.ollama_enabled,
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
            if !config.brain.enabled && !config.api.enabled {
                tracing::warn!(
                    "Both brain.enabled and api.enabled are false in config.json; nothing to serve, stopping cleanly."
                );
                return Ok(());
            }
            let target_bin = if !config.api.enabled {
                "aieco-brain"
            } else {
                "aieco-api"
            };
            let mut forward_args = vec![
                "--home".to_string(),
                home.display().to_string(),
                "--config".to_string(),
                config_path.display().to_string(),
            ];
            if no_model_boot {
                forward_args.push("--no-model-boot".to_string());
            }
            try_exec_sibling_binary(target_bin, &forward_args);

            if !config.api.enabled {
                tracing::info!(
                    "HTTP API is disabled in config.json (api.enabled = false); Brain core will run locally without binding an API port."
                );
            }
            if !config.brain.enabled {
                tracing::warn!(
                    "Brain core is disabled in config.json (brain.enabled = false); running API control-plane only without loading models."
                );
            } else if !no_model_boot && supervisor.always_load_when_idle {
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
            let api_enabled = config.api.enabled;
            let state = ApiState {
                supervisor: supervisor.clone(),
                token: Arc::from(api_token),
                output_dir,
                api_config: config.api.clone(),
            };
            let mut server = tokio::spawn(async move {
                if api_enabled {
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
            let exported = model_package::export_model_xz(
                &supervisor,
                &model_id,
                output.as_deref(),
                set_primary,
            )?;
            println!(
                "Exported model bundle '{}' (weights + metadata) to {}",
                model_id,
                exported.display()
            );
        }
        Commands::ImportModel {
            source,
            id,
            primary,
        } => {
            let profile =
                model_package::import_model_xz(&home, &config_path, &source, id, primary)?;
            println!(
                "Imported .xz model bundle '{}' into {} (visible to all Brain models){}.",
                profile.id,
                config_path.display(),
                if primary || profile.set_as_primary.unwrap_or(false) {
                    " (set as primary)"
                } else {
                    ""
                }
            );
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

#[cfg(test)]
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

#[cfg(test)]
fn extract_fenced_block<'a>(raw: &'a str, lang: &str) -> Option<&'a str> {
    let marker = format!("```{lang}");
    let start_idx = raw.find(&marker)?;
    let after_marker = &raw[start_idx + marker.len()..];
    let body_start = after_marker.find('\n').map(|i| i + 1)?;
    let rest = &after_marker[body_start..];
    let end_idx = rest.find("```")?;
    Some(rest[..end_idx].trim())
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

fn try_exec_sibling_binary(bin_name: &str, args: &[String]) {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let Some(dir) = exe.parent() else {
        return;
    };
    let sibling = dir.join(bin_name);
    if !sibling.is_file() {
        return;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = std::process::Command::new(&sibling).args(args).exec();
        tracing::warn!("Failed to exec {}: {err}", sibling.display());
    }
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
