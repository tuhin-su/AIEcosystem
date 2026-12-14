mod communicator;
mod config;
mod hardware;
mod onnx;
mod runtime;
mod security;
mod setup;

use anyhow::Result;
use clap::{Parser, Subcommand};
use communicator::{McpState, start_communicator};
use config::{EngineConfig, resolve_engine_home};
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
    about = "Local model brain for OpenClaw via MCP"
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
    /// Run the background model engine and MCP endpoint.
    Serve {
        /// Start the MCP endpoint without eagerly loading the primary model.
        #[arg(long)]
        no_model_boot: bool,
    },
    /// Show model and MCP listener configuration.
    Status,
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
    let mut config = EngineConfig::load_or_init(&config_path)?;
    config.resolve_paths(&home);
    config.ensure_dirs()?;
    let hardware =
        HardwareProfile::load_or_probe(&config.hardware_profile_path, cli.hardware_update)?;
    let supervisor = ModelSupervisor::load(home.clone(), &config, hardware)?;
    let mcp_token = config.load_or_create_mcp_token()?;

    match command {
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
                    "mcp": {
                        "enabled": config.mcp.enabled,
                        "url": format!("http://{}/mcp", config.mcp.http_bind),
                        "token_file": config.mcp.token_file,
                    },
                    "models": models,
                }))?
            );
        }
        Commands::Serve { no_model_boot } => {
            if !config.mcp.enabled {
                tracing::warn!(
                    "MCP is disabled in config; the model engine will stay available locally only."
                );
            }
            if !no_model_boot {
                let gaming = supervisor.poll_gaming_tick();
                if !gaming.active
                    && let Err(error) = supervisor.ensure_gpu_model(&supervisor.primary_model_id())
                {
                    tracing::warn!("Primary model will load on first MCP request: {error}");
                }
            }

            let bind = config.mcp.http_bind.clone();
            let output_dir = config.data_dir.clone();
            let state = McpState {
                supervisor: supervisor.clone(),
                token: Arc::from(mcp_token),
                output_dir,
            };
            let mut server = tokio::spawn(async move {
                if config.mcp.enabled {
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
                        anyhow::bail!("MCP listener stopped unexpectedly");
                    }
                    _ = shutdown_signal() => break,
                    _ = gaming_tick.tick() => { supervisor.poll_gaming_tick(); }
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
    }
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
