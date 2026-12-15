use aiecosystem::config::{EngineConfig, resolve_engine_home};
use aiecosystem::hardware::HardwareProfile;
use aiecosystem::runtime::ModelSupervisor;
use aiecosystem::security;
use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use std::time::Duration;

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
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "aiecosystem=info".into()),
        )
        .init();

    let cli = BrainCli::parse();
    let home = resolve_engine_home(cli.home.as_deref());
    let config_path = match cli.config {
        Some(p) if p.is_absolute() => p,
        Some(p) => home.join(p),
        None => home.join("config/config.json"),
    };
    let mut config = EngineConfig::load_or_init(&config_path)?;
    config.resolve_paths(&home);
    if !config.brain.enabled {
        tracing::warn!("brain.enabled is false in {}; aieco-brain exiting cleanly.", config_path.display());
        return Ok(());
    }
    config.ensure_dirs()?;
    let hardware = HardwareProfile::load_or_probe(&config.hardware_profile_path, cli.hardware_update)?;
    let supervisor = ModelSupervisor::load(home, &config, hardware)?;

    if !cli.no_model_boot && supervisor.always_load_when_idle {
        let gaming = supervisor.poll_lifecycle_tick();
        if !gaming.active
            && let Err(err) = supervisor.ensure_gpu_model(&supervisor.primary_model_id())
        {
            tracing::warn!("Primary model will load on demand: {err}");
        }
    }

    let poll_secs = supervisor
        .manifest
        .lifecycle
        .as_ref()
        .and_then(|l| l.gaming_poll_interval_secs)
        .unwrap_or(3)
        .max(1);
    let mut tick = tokio::time::interval(Duration::from_secs(poll_secs));
    tracing::info!("aieco-brain started (standalone mode, HTTP API not loaded).");

    loop {
        tokio::select! {
            _ = shutdown_signal() => break,
            _ = tick.tick() => { supervisor.poll_lifecycle_tick(); }
        }
    }
    supervisor.shutdown_all();
    Ok(())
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
