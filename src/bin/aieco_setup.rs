use aiecosystem::config::{EngineConfig, resolve_engine_home};
use aiecosystem::logging;
use aiecosystem::security;
use aiecosystem::setup;
use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "aieco-setup", version, about = "AIEcosystem runtime builder and installer")]
struct SetupCli {
    #[arg(long)]
    home: Option<PathBuf>,
    #[arg(long)]
    config: Option<PathBuf>,
    #[command(subcommand)]
    command: SetupCommands,
}

#[derive(Subcommand)]
enum SetupCommands {
    BuildOcrRuntime {
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        if_needed: bool,
    },
    PrepareOnnxRuntime {
        #[arg(long)]
        if_needed: bool,
    },
    PrepareInstall {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        install_home: PathBuf,
    },
    WriteServiceUnit {
        #[arg(long)]
        install_home: PathBuf,
        #[arg(long)]
        unit_path: PathBuf,
    },
}

fn backend_enabled_in_config(home: &Path, config_arg: Option<&Path>, backend: &str) -> Result<bool> {
    let config_path = match config_arg {
        Some(path) if path.is_absolute() => path.to_path_buf(),
        Some(path) => home.join(path),
        None => home.join("config/config.json"),
    };
    let mut config = EngineConfig::load_existing_or_default(&config_path)?;
    config.resolve_paths(home);
    let manifest_path = if config.manifest_path.is_absolute() {
        config.manifest_path
    } else {
        home.join(config.manifest_path)
    };
    if !manifest_path.is_file() {
        return Ok(false);
    }
    let raw = std::fs::read_to_string(&manifest_path)?;
    let parsed: toml::Value = toml::from_str(&raw)?;
    let enabled = parsed
        .get("models")
        .and_then(toml::Value::as_array)
        .is_some_and(|models| {
            models.iter().any(|m| {
                m.get("backend").and_then(toml::Value::as_str) == Some(backend)
                    && m.get("enabled").and_then(toml::Value::as_bool).unwrap_or(true)
            })
        });
    Ok(enabled)
}

#[tokio::main]
async fn main() -> Result<()> {
    security::enforce_master_runtime_identity()?;

    let cli = SetupCli::parse();
    let home = resolve_engine_home(cli.home.as_deref());
    let cfg_path = match cli.config.as_deref() {
        Some(path) if path.is_absolute() => path.to_path_buf(),
        Some(path) => home.join(path),
        None => home.join("config/config.json"),
    };
    if let Ok(mut cfg) = EngineConfig::load_existing_or_default(&cfg_path) {
        cfg.resolve_paths(&home);
        let _ = logging::init_process_logging(&cfg.log, true);
    }
    match cli.command {
        SetupCommands::BuildOcrRuntime { output, if_needed } => {
            if if_needed && !backend_enabled_in_config(&home, cli.config.as_deref(), "llama_ocr2")? {
                println!("No enabled OCR model configured; skipping OCR runtime build.");
                return Ok(());
            }
            let output = output.unwrap_or_else(|| home.join("runtimes/llama.cpp/llama-ocr2"));
            setup::build_ocr_runtime(&output, &home.join("target/ocr2-runtime")).await?;
        }
        SetupCommands::PrepareOnnxRuntime { if_needed } => {
            if if_needed && !backend_enabled_in_config(&home, cli.config.as_deref(), "onnx")? {
                println!("No enabled ONNX model configured; skipping ONNX Runtime setup.");
                return Ok(());
            }
            setup::prepare_onnx_runtime(&home).await?;
        }
        SetupCommands::PrepareInstall {
            source,
            install_home,
        } => {
            setup::prepare_install(&source, &install_home)?;
        }
        SetupCommands::WriteServiceUnit {
            install_home,
            unit_path,
        } => {
            setup::write_service_unit(&install_home, &unit_path)?;
        }
    }
    Ok(())
}
