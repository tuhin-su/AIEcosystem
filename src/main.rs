use aiecosystem::{
    communicator::{ApiState, start_communicator},
    completions, config_tui,
    config::{EngineConfig, ExternalProviderKind, LogLevel, SecretStore, resolve_engine_home},
    hardware::HardwareProfile,
    hf_minmap::{HfPullOptions, minmap_status_json, pull_batch_from_minmap, pull_from_minmap_or_hf},
    live_ui, logging, model_package,
    runtime::{self, ExternalProviderClient, ModelSupervisor},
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
    about = "Unified local multi-model Brain & inference engine (Unix IPC + optional OpenAI/Ollama HTTP APIs)",
    after_help = "\
COMMAND GROUPS:
  Engine & Monitoring:
    serve        Run the background model engine (`aieco-brain` / `aieco-api`)
    status       Dashboard of Brain, API, runtime hardware, and model readiness
    ls / ps      Inventory of configured/pulled models and live GPU/RAM usage
    debug        Interactive real-time monitor (zero disk history)
    log          View or configure 5-level structured flow logs

  Unified Brain & Shared LoRAs:
    brain        Inspect hard-coupled topology, mini system inject, on-demand peer details, or chat
    lora         List compatible/shared LoRAs, import local .safetensors, or pull HF LoRAs
    set-primary  Promote an enabled chat model as primary
    export-model / import-model   Share or import portable .xz model bundles
    external     Manage external API provider peers (NVIDIA NIM, OpenRouter, Anthropic, ...)

  Hugging Face Downloads:
    hf download  Pull any HF repo (`owner/repo`), `primary`, `default`, `all-loras`, or minmap alias
    hf minmap    Show minimal Hugging Face catalog and local install status

  Configuration & Shell:
    config / enable / disable     Toggle Brain, API, log, storage, or per-model flags
    completions                   Generate or install bash/zsh double-Tab completions"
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
    /// Show Brain, API listener, hardware, and model readiness summary.
    Status {
        /// Output full machine-readable JSON instead of the formatted dashboard.
        #[arg(long)]
        json: bool,
    },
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
    /// View or configure the 5-level runtime log system (error, warn, info, debug, trace).
    Log {
        #[command(subcommand)]
        action: Option<LogCommands>,
        /// Number of recent lines to display (`aieco log` default).
        #[arg(long, default_value_t = 50)]
        lines: usize,
        /// Follow newly written log lines live.
        #[arg(short, long)]
        follow: bool,
    },
    #[command(hide = true)]
    BuildOcrRuntime {
        /// Optional output directory for the built llama-server and libraries.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Skip building unless an enabled model in config/manifest uses the llama_ocr2 backend.
        #[arg(long)]
        if_needed: bool,
    },
    #[command(hide = true)]
    PrepareOnnxRuntime {
        /// Skip preparation unless an enabled model in config/manifest uses the onnx backend.
        #[arg(long)]
        if_needed: bool,
    },
    #[command(hide = true)]
    PrepareInstall {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        install_home: PathBuf,
    },
    #[command(hide = true)]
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
        /// Config key to set to true (e.g. brain.ocr, brain.external, api.enabled, all).
        key: Option<String>,
    },
    /// Disable a config flag (or open TUI if no key is given; supports 'all', 'brain.all', 'api.all', 'model:<id>').
    Disable {
        /// Config key to set to false (e.g. api.enabled, brain.external, all).
        key: Option<String>,
    },
    /// Register and manage external API model providers (NVIDIA, OpenRouter, Anthropic, Google, ...).
    External {
        #[command(subcommand)]
        action: ExternalCommands,
    },
    /// Show the minimal Hugging Face model & LoRA map (models/hf_minmap.toml) and local install status.
    Minmap {
        #[arg(long)]
        json: bool,
    },
    /// Download and register any model or LoRA from models/hf_minmap.toml or Hugging Face (owner/repo, 'primary', 'default', 'all-loras').
    #[command(visible_alias = "download")]
    Pull(PullArgs),
    /// Unified coupled Brain inspection, prompt preview, and direct local chat.
    Brain {
        #[command(subcommand)]
        action: BrainCommands,
    },
    /// Shared LoRA pool management: list compatible adapters, import .safetensors, or pull from HF.
    Lora {
        #[command(subcommand)]
        action: LoraCommands,
    },
    /// Hugging Face runtime downloader & minimal catalog (`aieco hf download <owner/repo|primary|default>`).
    Hf {
        #[command(subcommand)]
        action: HfCommands,
    },
    /// Import a local .safetensors LoRA after verifying compatible image model architecture (shared across matching models).
    ImportLora {
        /// Path to a local .safetensors LoRA file.
        source: PathBuf,
        /// Optional custom LoRA name/stem.
        #[arg(long)]
        id: Option<String>,
        /// Optional purpose note stored in config.json.
        #[arg(long)]
        purpose: Option<String>,
        /// Import even if no installed image model matches the detected architecture.
        #[arg(long)]
        force: bool,
    },
    /// Generate or install shell autocompletions (bash, zsh, install) for double-Tab support.
    Completions {
        /// Target shell or action: bash, zsh, or install.
        #[arg(default_value = "bash")]
        shell: String,
    },
}

#[derive(clap::Args, Clone)]
struct PullArgs {
    /// Minmap alias, HF repo (e.g. deepseek-ai/DeepSeek-V4.1-Flash-1214), 'primary', 'default', 'all-loras', or HF URL.
    target: String,
    /// Specific filename inside the HF repo.
    #[arg(long)]
    file: Option<String>,
    /// Custom local Brain model/LoRA ID alias.
    #[arg(long)]
    id: Option<String>,
    /// Entry kind: auto, model, or lora.
    #[arg(long)]
    kind: Option<String>,
    /// Preferred quantization when picking from a multi-GGUF HF repo (default Q4_K_M).
    #[arg(long)]
    quant: Option<String>,
    /// Purpose description stored in config/config.json.
    #[arg(long)]
    purpose: Option<String>,
    /// Comma-separated capabilities (e.g. chat,thinking,vision or embeddings).
    #[arg(long)]
    capabilities: Option<String>,
    /// Recommended context length.
    #[arg(long)]
    ctx: Option<u32>,
    /// GPU layer offload override (-1=auto, 0=CPU).
    #[arg(long)]
    gpu_layers: Option<i32>,
    /// Set the pulled model as the primary active model.
    #[arg(long)]
    primary: bool,
    /// Re-download even if the file is already present locally.
    #[arg(long)]
    force: bool,
}

#[derive(Subcommand)]
enum BrainCommands {
    /// Show live hard-coupled Brain topology, hardware envelope, peers, and shared LoRAs.
    Topology {
        #[arg(long)]
        json: bool,
    },
    /// Preview the compact [AIECO_INTERNAL_BRAIN] mini system inject seen by a model.
    #[command(visible_alias = "mini")]
    Prompt {
        /// Model ID (defaults to active primary model).
        model_id: Option<String>,
    },
    /// Preview the on-demand [AIECO_PEER_DETAILS] dossier returned when a model asks `{"inspect":[...]}`.
    Inspect {
        /// Peer model IDs or capability aliases to inspect (e.g. qwen_image_edit qwen3_14b_heavy).
        #[arg(required = true)]
        peers: Vec<String>,
        /// Calling model ID context (defaults to primary model).
        #[arg(long)]
        from: Option<String>,
    },
    /// Run a direct non-API turn against the local Brain engine.
    Chat {
        /// Prompt text to send.
        prompt: String,
        /// Override model ID (defaults to primary).
        #[arg(long)]
        model: Option<String>,
        /// Disable hard-coupled internal delegation for this turn.
        #[arg(long)]
        no_brain: bool,
        /// Disable Soul/personality injection for this turn.
        #[arg(long)]
        no_soul: bool,
    },
}

#[derive(Subcommand)]
enum LoraCommands {
    /// List usable shared/compatible LoRA adapters discovered for image models.
    #[command(visible_alias = "ls")]
    List {
        /// Filter to LoRAs usable by a specific image model ID.
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Import a local .safetensors LoRA into the shared pool after architecture verification.
    Import {
        source: PathBuf,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        purpose: Option<String>,
        #[arg(long)]
        force: bool,
    },
    /// Download a compatible LoRA from hf_minmap or Hugging Face (`owner/repo`).
    #[command(visible_alias = "download")]
    Pull(PullArgs),
}

#[derive(Subcommand)]
enum HfCommands {
    /// Download any HF repo (owner/repo), LoRA, minmap alias, 'primary', 'default', or 'all-loras'.
    #[command(visible_alias = "pull")]
    Download(PullArgs),
    /// Show hf_minmap.toml entries and install status.
    #[command(visible_alias = "list")]
    Minmap {
        #[arg(long)]
        json: bool,
    },
    /// Download/ensure a model from HF or minmap and set it as primary_model.
    SetPrimary(PullArgs),
}

#[derive(Subcommand)]
enum ExternalCommands {
    /// Register an external provider model as a Brain component (interactive unless --model is passed).
    Add {
        /// Provider preset or profile name (nvidia, openrouter, anthropic, google, openai, groq, together, deepseek, mistral, custom).
        provider: Option<String>,
        /// Remote upstream model identifier (e.g. nvidia/llama-3.1-nemotron-70b-instruct, claude-3-7-sonnet-latest).
        #[arg(long)]
        model: Option<String>,
        /// Local Brain model alias ID.
        #[arg(long)]
        id: Option<String>,
        /// API key to store safely in config/secrets.json (0600).
        #[arg(long)]
        api_key: Option<String>,
        /// Environment variable containing the API key.
        #[arg(long)]
        api_key_env: Option<String>,
        /// Override provider base URL.
        #[arg(long)]
        base_url: Option<String>,
        /// Comma-separated capabilities (e.g. chat,vision,thinking,embeddings).
        #[arg(long)]
        capabilities: Option<String>,
        /// Model purpose summary shown in Brain catalogs.
        #[arg(long)]
        purpose: Option<String>,
        /// Recommended context window size.
        #[arg(long)]
        ctx: Option<u32>,
        /// Promote this external model as the primary Brain model.
        #[arg(long)]
        primary: bool,
    },
    /// List registered external provider models and credential status.
    List {
        /// Output JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Query live available model IDs from a configured external provider.
    Models {
        /// Provider name (nvidia, openrouter, anthropic, google, openai, ...).
        provider: String,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        api_key_env: Option<String>,
    },
    /// Send a lightweight probe prompt to verify a registered external Brain component.
    Test {
        /// Registered external model ID.
        model_id: String,
    },
    /// Remove a registered external model from config.json.
    Remove {
        /// Registered external model ID.
        model_id: String,
    },
}

#[derive(Subcommand)]
enum LogCommands {
    /// Print recent readable timestamped log lines.
    Tail {
        #[arg(long, default_value_t = 50)]
        lines: usize,
        #[arg(short, long)]
        follow: bool,
    },
    /// Set active log level: 1=error, 2=warn, 3=info, 4=debug, 5=trace.
    Level {
        /// Level (1..5 or error|warn|info|debug|trace).
        value: String,
    },
    /// Enable runtime logging (log.enabled = true).
    Enable,
    /// Disable runtime logging (log.enabled = false; log code stays unloaded).
    Disable,
    /// Show log status, file path, and all 5 supported levels.
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Truncate/remove persisted log files.
    Clear,
}

#[tokio::main]
async fn main() -> Result<()> {
    security::enforce_master_runtime_identity()?;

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
        Commands::Minmap { json }
        | Commands::Hf {
            action: HfCommands::Minmap { json },
        } => {
            let cfg_path = cli
                .config
                .clone()
                .unwrap_or_else(|| setup_home.join("config/config.json"));
            let status = minmap_status_json(&setup_home, &cfg_path)?;
            if *json {
                println!("{}", serde_json::to_string_pretty(&status)?);
            } else {
                println!(
                    "HF Minmap: {} ({}/{} installed locally)",
                    status["minmap_path"].as_str().unwrap_or("models/hf_minmap.toml"),
                    status["installed_count"].as_u64().unwrap_or(0),
                    status["count"].as_u64().unwrap_or(0)
                );
                if let Some(entries) = status["entries"].as_array() {
                    for entry in entries {
                        let id = entry["id"].as_str().unwrap_or("?");
                        let kind = entry["kind"].as_str().unwrap_or("model");
                        let repo = entry["hf_repo"].as_str().unwrap_or("");
                        let installed = entry["installed"].as_bool().unwrap_or(false);
                        let reg = entry["registered"].as_bool().unwrap_or(false);
                        let mark = if installed { "INSTALLED" } else { "remote   " };
                        let reg_tag = if reg { " registered" } else { "" };
                        let size = entry["size_mib"]
                            .as_f64()
                            .map(|s| format!("{s:.1} MiB"))
                            .unwrap_or_else(|| "-".to_string());
                        println!("  [{mark}] {id:<44} {kind:<6} {size:>10}  {repo}{reg_tag}");
                    }
                }
            }
            return Ok(());
        }
        Commands::Pull(pull_args) => {
            let cfg_path = cli
                .config
                .clone()
                .unwrap_or_else(|| setup_home.join("config/config.json"));
            run_hf_pull_cli(&setup_home, &cfg_path, pull_args).await?;
            return Ok(());
        }
        Commands::Hf { action } => {
            let cfg_path = cli
                .config
                .clone()
                .unwrap_or_else(|| setup_home.join("config/config.json"));
            match action {
                HfCommands::Download(pull_args) => {
                    run_hf_pull_cli(&setup_home, &cfg_path, pull_args).await?;
                }
                HfCommands::SetPrimary(pull_args) => {
                    let mut p_args = pull_args.clone();
                    p_args.primary = true;
                    run_hf_pull_cli(&setup_home, &cfg_path, &p_args).await?;
                }
                HfCommands::Minmap { .. } => unreachable!(),
            }
            return Ok(());
        }
        Commands::ImportLora {
            source,
            id,
            purpose,
            force,
        } => {
            let cfg_path = cli
                .config
                .clone()
                .unwrap_or_else(|| setup_home.join("config/config.json"));
            let lora = model_package::import_lora_file(
                &setup_home,
                &cfg_path,
                source,
                id.as_deref(),
                purpose.as_deref(),
                *force,
            )?;
            notify_running_brain_reload(&setup_home, &cfg_path);
            println!("{}", serde_json::to_string_pretty(&lora)?);
            return Ok(());
        }
        Commands::Lora { action } => {
            let cfg_path = cli
                .config
                .clone()
                .unwrap_or_else(|| setup_home.join("config/config.json"));
            match action {
                LoraCommands::Import {
                    source,
                    id,
                    purpose,
                    force,
                } => {
                    let lora = model_package::import_lora_file(
                        &setup_home,
                        &cfg_path,
                        source,
                        id.as_deref(),
                        purpose.as_deref(),
                        *force,
                    )?;
                    notify_running_brain_reload(&setup_home, &cfg_path);
                    println!("{}", serde_json::to_string_pretty(&lora)?);
                    return Ok(());
                }
                LoraCommands::Pull(pull_args) => {
                    let mut p_args = pull_args.clone();
                    if p_args.kind.is_none() {
                        p_args.kind = Some("lora".to_string());
                    }
                    run_hf_pull_cli(&setup_home, &cfg_path, &p_args).await?;
                    return Ok(());
                }
                LoraCommands::List { .. } => {}
            }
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
        let raw_reg = reg_path.to_string_lossy();
        let looks_external = !reg_path.exists()
            && (raw_reg.eq_ignore_ascii_case("external")
                || ExternalProviderKind::from_str_name(&raw_reg).is_some()
                || raw_reg
                    .split_once(':')
                    .is_some_and(|(p, _)| ExternalProviderKind::from_str_name(p).is_some()));
        if looks_external {
            return model_package::register_external_interactive(
                &home,
                &config_path,
                Some(&raw_reg),
            )
            .await;
        }
        return model_package::register_model_interactive(&home, &config_path, reg_path);
    }
    let mut config = EngineConfig::load_existing_or_default(&config_path)?;
    config.resolve_paths(&home);
    match &command {
        Commands::Ls { json } => return live_ui::run_ls(&home, &config, *json).await,
        Commands::Ps { watch, json } => return live_ui::run_ps(&config, *watch, *json).await,
        Commands::Debug { no_tui } => return live_ui::run_debug(&config, *no_tui).await,
        Commands::Log {
            action,
            lines,
            follow,
        } => {
            return run_log_command(&home, &config_path, action.as_ref(), *lines, *follow).await;
        }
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
        Commands::External { action } => {
            match action {
                ExternalCommands::Add {
                    provider,
                    model: Some(remote_model),
                    id,
                    api_key,
                    api_key_env,
                    base_url,
                    capabilities,
                    purpose,
                    ctx,
                    primary,
                } => {
                    let prov_str = provider.as_deref().unwrap_or("openai");
                    let caps = capabilities.as_deref().map(|raw| {
                        raw.split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .collect::<Vec<_>>()
                    });
                    let profile = model_package::register_external_model(
                        &home,
                        &config_path,
                        model_package::ExternalRegistrationInput {
                            provider: prov_str.to_string(),
                            remote_model: remote_model.clone(),
                            model_id: id.clone(),
                            api_key: api_key.clone(),
                            api_key_env: api_key_env.clone(),
                            base_url: base_url.clone(),
                            purpose: purpose.clone(),
                            capabilities: caps,
                            recommended_ctx: *ctx,
                            set_as_primary: *primary,
                        },
                    )?;
                    println!(
                        "Registered external Brain component '{}' ({}:{}) into {}.",
                        profile.id,
                        profile.provider.as_deref().unwrap_or("external"),
                        profile.remote_model.as_deref().unwrap_or(""),
                        config_path.display()
                    );
                }
                ExternalCommands::Add { provider, .. } => {
                    model_package::register_external_interactive(
                        &home,
                        &config_path,
                        provider.as_deref(),
                    )
                    .await?;
                }
                ExternalCommands::List { json } => {
                    model_package::list_external_models(&home, &config_path, *json)?;
                }
                ExternalCommands::Models {
                    provider,
                    base_url,
                    api_key_env,
                } => {
                    let kind = ExternalProviderKind::from_str_name(provider)
                        .ok_or_else(|| anyhow::anyhow!("Unknown provider preset '{provider}'"))?;
                    let store = SecretStore::load(&config.secrets_file).unwrap_or_default();
                    let (key, _) = store
                        .resolve_api_key(
                            "",
                            kind.canonical_name(),
                            api_key_env.as_deref(),
                            None,
                            kind.default_env_var(),
                        )
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "No API key found for {} (set {} or add it via 'aieco external add {}')",
                                kind.display_name(),
                                api_key_env.as_deref().unwrap_or(kind.default_env_var()),
                                kind.canonical_name()
                            )
                        })?;
                    let list = ExternalProviderClient::list_remote_models(
                        kind,
                        base_url.as_deref(),
                        &key,
                    )
                    .await?;
                    for item in list {
                        println!("{item}");
                    }
                }
                ExternalCommands::Test { model_id } => {
                    model_package::test_external_model(&home, &config_path, model_id).await?;
                }
                ExternalCommands::Remove { model_id } => {
                    model_package::remove_external_model(&config_path, model_id)?;
                }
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
    supervisor.set_config_path(&config_path);
    let api_token = config.load_or_create_api_token()?;

    match command {
        Commands::Ls { .. }
        | Commands::Ps { .. }
        | Commands::Debug { .. }
        | Commands::Log { .. }
        | Commands::Config
        | Commands::Enable { .. }
        | Commands::Disable { .. }
        | Commands::External { .. }
        | Commands::Completions { .. } => unreachable!(),
        Commands::Lora { action: LoraCommands::List { model, json } } => {
            let loras_val = supervisor.all_available_loras_json();
            let all_items = loras_val.as_array().cloned().unwrap_or_default();
            let filtered: Vec<_> = all_items
                .into_iter()
                .filter(|row| {
                    model.as_deref().is_none_or(|mid| {
                        row["model"].as_str() == Some(mid)
                            || row["compatible_models"]
                                .as_array()
                                .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some(mid)))
                    })
                })
                .collect();
            if json {
                println!("{}", serde_json::to_string_pretty(&filtered)?);
                return Ok(());
            }
            println!("Shared & Compatible LoRAs ({} usable):", filtered.len());
            println!(
                "{:<46} {:<16} {:<20} {:>8}  {}",
                "LORA", "ARCH", "COMPAT MODELS", "SIZE", "PURPOSE"
            );
            println!("{}", "-".repeat(110));
            for row in &filtered {
                let name = row["name"].as_str().unwrap_or("");
                let arches = row["compatible_architectures"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str())
                            .collect::<Vec<_>>()
                            .join(",")
                    })
                    .unwrap_or_else(|| "-".to_string());
                let compat = row["compatible_models"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str())
                            .collect::<Vec<_>>()
                            .join(",")
                    })
                    .unwrap_or_else(|| row["model"].as_str().unwrap_or("-").to_string());
                let sz = row["size_mib"].as_f64().unwrap_or(0.0);
                let purp = row["purpose"].as_str().unwrap_or("");
                println!(
                    "{:<46} {:<16} {:<20} {:>6.1}M  {}",
                    name, arches, compat, sz, purp
                );
            }
            return Ok(());
        }
        Commands::Lora { .. } => unreachable!(),
        Commands::Brain { action } => {
            match action {
                BrainCommands::Topology { json } => {
                    let topo = supervisor.brain_topology_json();
                    if json {
                        println!("{}", serde_json::to_string_pretty(&topo)?);
                    } else {
                        println!(
                            "AIEcosystem Brain (coupled={}, soul={}, primary={})",
                            topo["coupled_brain"].as_bool().unwrap_or(false),
                            topo["soul_enabled"].as_bool().unwrap_or(false),
                            topo["primary_model"].as_str().unwrap_or("-")
                        );
                        if let Some(gpus) = topo["hardware"]["gpus"].as_array() {
                            for g in gpus {
                                println!(
                                    "  GPU: {} ({}/{} MiB free VRAM) | Host RAM: {} MiB",
                                    g["name"].as_str().unwrap_or("GPU"),
                                    g["vram_free_mib"].as_u64().unwrap_or(0),
                                    g["vram_total_mib"].as_u64().unwrap_or(0),
                                    topo["hardware"]["ram_total_mib"].as_u64().unwrap_or(0)
                                );
                            }
                        }
                        if let Some(models) = topo["models"].as_array() {
                            println!("  Available Peers ({}):", models.len());
                            for m in models {
                                let caps = m["capabilities"]
                                    .as_array()
                                    .map(|a| {
                                        a.iter()
                                            .filter_map(|v| v.as_str())
                                            .collect::<Vec<_>>()
                                            .join(",")
                                    })
                                    .unwrap_or_default();
                                println!(
                                    "    - {:<24} [{:<10}] [{}]",
                                    m["id"].as_str().unwrap_or("?"),
                                    m["backend"].as_str().unwrap_or("llama"),
                                    caps
                                );
                            }
                        }
                        if let Some(loras) = topo["loras"].as_array() {
                            println!(
                                "  Usable/Shared LoRAs: {} (none loaded by default)",
                                loras.len()
                            );
                        }
                    }
                }
                BrainCommands::Prompt { model_id } => {
                    let mid = model_id
                        .clone()
                        .unwrap_or_else(|| supervisor.primary_model_id());
                    println!("{}", supervisor.build_internal_brain_prompt(&mid));
                }
                BrainCommands::Inspect { peers, from } => {
                    let caller = from
                        .clone()
                        .unwrap_or_else(|| supervisor.primary_model_id());
                    println!("{}", supervisor.inspect_peers_details(&caller, &peers, None));
                }
                BrainCommands::Chat {
                    prompt,
                    model,
                    no_brain,
                    no_soul,
                } => {
                    let target = model
                        .clone()
                        .unwrap_or_else(|| supervisor.primary_model_id());
                    let payload = json!({
                        "model": target,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": false,
                        "internal_brain": !no_brain,
                        "soul": !no_soul,
                        "_aieco_source": "CLI brain chat",
                    });
                    match supervisor.openai_chat_completions(&target, payload).await? {
                        runtime::OpenAiChatResponse::Json(body) => {
                            let text = body
                                .pointer("/choices/0/message/content")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("");
                            println!("{text}");
                            if let Some(chain) = body
                                .get("aieco_delegation_chain")
                                .and_then(serde_json::Value::as_array)
                                && !chain.is_empty()
                            {
                                let hops: Vec<_> = chain
                                    .iter()
                                    .filter_map(|v| v.as_str())
                                    .collect();
                                eprintln!("[brain delegation_chain: {}]", hops.join(" -> "));
                            }
                        }
                        runtime::OpenAiChatResponse::UpstreamError { status, body } => {
                            anyhow::bail!("Chat error ({status}): {body}");
                        }
                        _ => {}
                    }
                }
            }
            return Ok(());
        }
        Commands::Status { json } => {
            let avail_models = supervisor.runtime_models_snapshot();
            let models = avail_models
                .iter()
                .map(|model| {
                    let is_ext = model.is_external();
                    let path = if is_ext {
                        PathBuf::from(&model.path)
                    } else {
                        supervisor.resolve_asset(&model.path)
                    };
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
                                .find_runtime_model(id)
                                .is_some_and(|encoder| supervisor.resolve_asset(&encoder.path).is_file())
                        });
                    json!({
                        "id":model.id,
                        "enabled":supervisor.is_model_enabled(model),
                        "available":supervisor.model_is_available(model),
                        "backend":model.backend.as_deref().unwrap_or("llama"),
                        "architecture":model.architecture,
                        "provider":model.provider,
                        "remote_model":model.remote_model,
                        "capabilities":model.capabilities,
                        "path":path,
                        "exists":if is_ext { supervisor.model_assets_exist(model) } else { path.is_file() },
                        "mmproj_exists":mmproj.as_ref().is_none_or(|p| p.is_file()),
                        "vae_exists":vae.as_ref().is_none_or(|p| p.is_file()),
                        "encoder_exists":encoder_exists,
                        "backend_ready":supervisor.runtime_backend_ready(model),
                    })
                })
                .collect::<Vec<_>>();
            let lora_count = supervisor
                .all_available_loras_json()
                .as_array()
                .map_or(0, Vec::len);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "service": "aiecosystem-brain",
                        "primary_model": supervisor.primary_model_id(),
                        "single_model_mode": config.single_model_mode,
                        "runtime": supervisor.status(),
                        "brain": config.brain,
                        "log": config.log,
                        "shared_loras_usable": lora_count,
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
            } else {
                let ready_count = models.iter().filter(|m| m["available"] == true).count();
                println!("AIEcosystem Status");
                println!("  Home       : {}", home.display());
                println!("  Primary    : {}", supervisor.primary_model_id());
                println!(
                    "  Brain      : enabled={} | coupled={} | soul={} | shared_loras={}",
                    config.brain.enabled, config.brain.internal_brain, config.brain.soul, lora_count
                );
                if config.api.enabled {
                    println!(
                        "  HTTP API   : enabled (OpenAI=http://{}/v1, Ollama=http://{})",
                        config.api.http_bind, config.api.http_bind
                    );
                } else {
                    println!(
                        "  HTTP API   : disabled (non-API Brain IPC at {}/brain.sock)",
                        config.data_dir.display()
                    );
                }
                println!(
                    "  Logs       : enabled={} | level={}",
                    config.log.enabled, config.log.level
                );
                println!("  Models     : {}/{} ready", ready_count, models.len());
                for m in &models {
                    let mark = if m["available"] == true { "OK" } else { "MISSING" };
                    let id = m["id"].as_str().unwrap_or("");
                    let bk = m["backend"].as_str().unwrap_or("llama");
                    println!("    [{mark:<7}] {id:<26} ({bk})");
                }
            }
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
            if let Some(logger) = logging::init_process_logging(&config.log, true)? {
                supervisor.set_logger(Some(logger));
            }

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
            notify_running_brain_reload(&home, &config_path);
            println!(
                "Primary model set to '{}' in {}.",
                model_id,
                config_path.display()
            );
        }
        Commands::Minmap { .. }
        | Commands::Pull(..)
        | Commands::Hf { .. }
        | Commands::Lora { .. }
        | Commands::Brain { .. }
        | Commands::ImportLora { .. } => {}
    }
    Ok(())
}

async fn run_hf_pull_cli(home: &Path, cfg_path: &Path, args: &PullArgs) -> Result<()> {
    let norm = args.target.trim().to_ascii_lowercase();
    if matches!(
        norm.as_str(),
        "default" | "defaults" | "all-default" | "all_default" | "all-loras" | "all_loras"
    ) {
        let results = pull_batch_from_minmap(home, cfg_path, &norm, args.force).await?;
        notify_running_brain_reload(home, cfg_path);
        println!("{}", serde_json::to_string_pretty(&results)?);
        return Ok(());
    }
    let caps_vec = args.capabilities.as_deref().map(|s| {
        s.split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
    });
    let result = pull_from_minmap_or_hf(
        home,
        cfg_path,
        HfPullOptions {
            target: args.target.clone(),
            file: args.file.clone(),
            id: args.id.clone(),
            kind: args.kind.clone(),
            quant: args.quant.clone(),
            purpose: args.purpose.clone(),
            capabilities: caps_vec.filter(|v| !v.is_empty()),
            ctx: args.ctx,
            gpu_layers: args.gpu_layers,
            primary: args.primary,
            force: args.force,
        },
    )
    .await?;
    notify_running_brain_reload(home, cfg_path);
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn notify_running_brain_reload(home: &Path, config_path: &Path) {
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::net::UnixStream;
        let Ok(mut cfg) = EngineConfig::load_existing_or_default(config_path) else {
            return;
        };
        cfg.resolve_paths(home);
        let sock = cfg.data_dir.join("brain.sock");
        if !sock.exists() {
            return;
        }
        if let Ok(mut stream) = UnixStream::connect(&sock) {
            let _ = stream.set_write_timeout(Some(Duration::from_millis(300)));
            let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
            let _ = stream.write_all(b"{\"action\":\"reload\"}\n");
        }
    }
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

async fn run_log_command(
    home: &Path,
    config_path: &Path,
    action: Option<&LogCommands>,
    default_lines: usize,
    default_follow: bool,
) -> Result<()> {
    match action {
        Some(LogCommands::Enable) => {
            let mut raw = EngineConfig::load_or_init(config_path)?;
            raw.log.enabled = true;
            raw.save(config_path)?;
            println!(
                "Enabled runtime logging in {} (level={} [L{}]). Restart or reload daemon to apply live.",
                config_path.display(),
                raw.log.level,
                raw.log.level.level_num()
            );
            Ok(())
        }
        Some(LogCommands::Disable) => {
            let mut raw = EngineConfig::load_or_init(config_path)?;
            raw.log.enabled = false;
            raw.save(config_path)?;
            println!(
                "Disabled runtime logging in {} (log subsystem stays unloaded when disabled).",
                config_path.display()
            );
            Ok(())
        }
        Some(LogCommands::Level { value }) => {
            let Some(level) = LogLevel::parse(value) else {
                anyhow::bail!(
                    "Invalid log level '{value}'. Expected 1..=5 or error|warn|info|debug|trace"
                );
            };
            let mut raw = EngineConfig::load_or_init(config_path)?;
            raw.log.level = level;
            raw.save(config_path)?;
            println!(
                "Set log.level = {} (L{}: {}) in {}.",
                level,
                level.level_num(),
                level.description(),
                config_path.display()
            );
            Ok(())
        }
        Some(LogCommands::Clear) => {
            let mut cfg = EngineConfig::load_existing_or_default(config_path)?;
            cfg.resolve_paths(home);
            logging::clear_logs(&cfg.log)?;
            println!("Cleared runtime log files in {}", cfg.log.dir.display());
            Ok(())
        }
        Some(LogCommands::Status { json }) => {
            let mut cfg = EngineConfig::load_existing_or_default(config_path)?;
            cfg.resolve_paths(home);
            let path = cfg.log.log_file_path();
            let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            if *json {
                let levels: Vec<serde_json::Value> = LogLevel::ALL
                    .iter()
                    .map(|l| {
                        serde_json::json!({
                            "num": l.level_num(),
                            "name": l.as_str(),
                            "description": l.description(),
                        })
                    })
                    .collect();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "enabled": cfg.log.enabled,
                        "level": cfg.log.level,
                        "level_num": cfg.log.level.level_num(),
                        "console": cfg.log.console,
                        "dir": cfg.log.dir,
                        "file": path,
                        "exists": path.is_file(),
                        "size_bytes": size_bytes,
                        "max_size_mib": cfg.log.max_size_mib,
                        "max_files": cfg.log.max_files,
                        "levels": levels,
                    }))?
                );
            } else {
                println!(
                    "Log enabled: {} (if false, log subsystem is not loaded)\nActive level: {} (L{} — {})\nLog file: {} ({} bytes)\nConsole mirror: {}\n\nAvailable 5 levels:",
                    cfg.log.enabled,
                    cfg.log.level,
                    cfg.log.level.level_num(),
                    cfg.log.level.description(),
                    path.display(),
                    size_bytes,
                    cfg.log.console,
                );
                for lvl in LogLevel::ALL {
                    let marker = if lvl == cfg.log.level { "*" } else { " " };
                    println!("  {marker} L{} {:<5} - {}", lvl.level_num(), lvl, lvl.description());
                }
            }
            Ok(())
        }
        Some(LogCommands::Tail { lines, follow }) => {
            tail_log_file(home, config_path, *lines, *follow).await
        }
        None => tail_log_file(home, config_path, default_lines, default_follow).await,
    }
}

async fn tail_log_file(
    home: &Path,
    config_path: &Path,
    max_lines: usize,
    follow: bool,
) -> Result<()> {
    let mut cfg = EngineConfig::load_existing_or_default(config_path)?;
    cfg.resolve_paths(home);
    let path = cfg.log.log_file_path();
    let lines = logging::read_recent_logs(&cfg.log, max_lines)?;
    if lines.is_empty() && !follow {
        if !cfg.log.enabled {
            println!("Logging is currently disabled (log.enabled = false). Enable via `aieco log enable`.");
        } else {
            println!("No log entries recorded yet at {}.", path.display());
        }
        return Ok(());
    }
    for line in &lines {
        println!("{line}");
    }
    if !follow {
        return Ok(());
    }
    use std::io::{Read, Seek, SeekFrom};
    println!("--- Following {} (Ctrl-C to stop) ---", path.display());
    let mut pos = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let mut carry = String::new();
    loop {
        tokio::select! {
            _ = shutdown_signal() => break,
            _ = tokio::time::sleep(Duration::from_millis(250)) => {
                let len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                if len < pos {
                    // Rotated or truncated.
                    pos = 0;
                    carry.clear();
                }
                if len > pos
                    && let Ok(mut file) = std::fs::File::open(&path)
                    && file.seek(SeekFrom::Start(pos)).is_ok()
                {
                    let mut buf = String::new();
                    if file.read_to_string(&mut buf).is_ok() && !buf.is_empty() {
                        pos += buf.len() as u64;
                        carry.push_str(&buf);
                        while let Some(idx) = carry.find('\n') {
                            let line = carry[..idx].trim_end_matches('\r');
                            println!("{line}");
                            carry.drain(..=idx);
                        }
                    }
                }
            }
        }
    }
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
