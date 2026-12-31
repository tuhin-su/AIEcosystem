use crate::config::EngineConfig;
use crate::hardware::HardwareProfile;
use crate::markdown_term::render_markdown;
use crate::runtime::ModelSupervisor;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{self, IsTerminal, Write};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::time::{Duration, Instant};

const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const CYAN: &str = "\x1b[36m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";
const MAGENTA: &str = "\x1b[35m";
const BLUE: &str = "\x1b[34m";

async fn fetch_live_ps_from_unix_sock(sock_path: &Path) -> Result<Value> {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixStream;
    let stream = UnixStream::connect(sock_path)
        .await
        .with_context(|| format!("Failed to connect to {}", sock_path.display()))?;
    let (reader, mut writer) = stream.into_split();
    writer.write_all(b"{\"action\":\"ps\"}\n").await?;
    let mut line = String::new();
    BufReader::new(reader).read_line(&mut line).await?;
    let resp: Value = serde_json::from_str(line.trim())?;
    if !resp["ok"].as_bool().unwrap_or(false) {
        bail!("brain.sock ps error: {}", resp["error"]);
    }
    Ok(resp["ps"].clone())
}

async fn fetch_live_ps(config: &EngineConfig) -> Result<Value> {
    let sock_path = config.data_dir.join("brain.sock");
    fetch_live_ps_from_unix_sock(&sock_path).await
}

fn format_size(mib: f64) -> String {
    if mib >= 1024.0 {
        format!("{:.1} GiB", mib / 1024.0)
    } else if mib > 0.0 {
        format!("{mib:.0} MiB")
    } else {
        "-".to_string()
    }
}

fn render_bar(used: u64, total: u64, width: usize) -> String {
    if total == 0 || width == 0 {
        return "-".repeat(width.max(4));
    }
    let ratio = (used as f64 / total as f64).clamp(0.0, 1.0);
    let filled = (ratio * width as f64).round() as usize;
    let color = if ratio >= 0.85 {
        RED
    } else if ratio >= 0.65 {
        YELLOW
    } else {
        GREEN
    };
    format!(
        "{color}{}{DIM}{}{RESET} {:>3.0}%",
        "█".repeat(filled.min(width)),
        "░".repeat(width.saturating_sub(filled)),
        ratio * 100.0
    )
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let mut out: String = s.chars().take(keep).collect();
    out.push('…');
    out
}

pub async fn run_ls(home: &Path, config: &EngineConfig, as_json: bool) -> Result<()> {
    let hardware = HardwareProfile::load_or_probe(&config.hardware_profile_path, false)?;
    let supervisor = ModelSupervisor::load(home.to_path_buf(), config, hardware)?;
    let live_ps = fetch_live_ps(config).await.ok();

    let active_id = live_ps
        .as_ref()
        .and_then(|v| v.get("active_model"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let primary_id = live_ps
        .as_ref()
        .and_then(|v| v.get("primary_model"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| supervisor.primary_model_id());

    let mut rows = Vec::new();
    for m in supervisor.runtime_models_snapshot() {
        if !supervisor.is_model_enabled(&m) {
            continue;
        }
        let avail = supervisor.model_is_available(&m);
        let is_active = active_id
            .as_deref()
            .is_some_and(|a| a == m.id || a.starts_with(&format!("{} ", m.id)));
        let is_primary = m.id == primary_id;
        let state = if !avail {
            "missing"
        } else if is_active {
            "active"
        } else if is_primary {
            "primary"
        } else {
            "idle"
        };
        let total_mib = m.size_mib + m.mmproj_size_mib.unwrap_or(0.0);
        let backend_display = if m.is_external() {
            format!("ext:{}", m.provider.as_deref().unwrap_or("api"))
        } else {
            m.backend.as_deref().unwrap_or("llama").to_string()
        };
        rows.push(json!({
            "id": m.id,
            "state": state,
            "backend": backend_display,
            "provider": m.provider,
            "remote_model": m.remote_model,
            "tier": m.tier,
            "ctx": m.recommended_ctx.unwrap_or(0),
            "size_mib": total_mib,
            "capabilities": m.capabilities.clone().unwrap_or_default(),
            "purpose": m.purpose.clone().unwrap_or_default(),
        }));
    }

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "daemon_online": live_ps.is_some(),
                "primary_model": primary_id,
                "active_model": active_id,
                "models": rows,
            }))?
        );
        return Ok(());
    }

    let daemon_tag = if live_ps.is_some() {
        format!("{GREEN}● live{RESET} (brain.sock)")
    } else {
        format!("{DIM}○ daemon offline (manifest view){RESET}")
    };
    println!("{BOLD}{CYAN}AIEcosystem Models{RESET}  {daemon_tag}");
    println!(
        "{DIM}{:<22} {:<10} {:<16} {:>7} {:>9}  {}{RESET}",
        "MODEL", "STATE", "BACKEND", "CTX", "SIZE", "CAPABILITIES"
    );
    println!("{DIM}{}{RESET}", "─".repeat(92));
    for r in &rows {
        let id = r["id"].as_str().unwrap_or("");
        let state = r["state"].as_str().unwrap_or("");
        let backend = r["backend"].as_str().unwrap_or("");
        let ctx = r["ctx"].as_u64().unwrap_or(0);
        let size = format_size(r["size_mib"].as_f64().unwrap_or(0.0));
        let caps = r["capabilities"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        let state_badge = match state {
            "active" => format!("{GREEN}{BOLD}● active {RESET}"),
            "primary" => format!("{CYAN}★ primary{RESET}"),
            "missing" => format!("{RED}✗ missing{RESET}"),
            _ => format!("{DIM}○ idle   {RESET}"),
        };
        let ctx_s = if ctx > 0 {
            ctx.to_string()
        } else {
            "-".to_string()
        };
        println!(
            "{BOLD}{:<22}{RESET} {}  {:<16} {:>7} {:>9}  {DIM}{}{RESET}",
            truncate_str(id, 22),
            state_badge,
            truncate_str(backend, 16),
            ctx_s,
            size,
            caps
        );
    }
    Ok(())
}

fn render_ps_text(ps: &Value, width: usize) -> String {
    let mut out = String::new();
    let ts = ps["ts"].as_str().unwrap_or("--:--:--");
    let primary = ps["primary_model"].as_str().unwrap_or("-");
    let active = ps["active_model"].as_str();
    let active_op = ps["active_op"].as_str();
    let active_reqs = ps["active_requests"].as_u64().unwrap_or(0);
    let idle_for = ps["idle_for_secs"].as_u64();
    let idle_limit = ps["idle_unload_secs"].as_u64().unwrap_or(0);
    let always_on = ps["always_load_when_idle"].as_bool().unwrap_or(false);
    let gaming = ps["gaming_mode"].as_bool().unwrap_or(false);
    let cpu_pct = ps["host_cpu_pct"].as_f64().unwrap_or(0.0);
    let ram_used = ps["host_ram_used_mib"].as_u64().unwrap_or(0);
    let ram_total = ps["host_ram_total_mib"].as_u64().unwrap_or(0);

    let w = width.clamp(68, 120);
    out.push_str(&format!(
        "{BOLD}{CYAN}╭─ AIEcosystem Live PS ─ {ts} {RESET}{DIM}{}{RESET}\n",
        "─".repeat(w.saturating_sub(34))
    ));

    let model_line = match active {
        Some(m) => format!("{GREEN}{BOLD}● {m}{RESET}"),
        None => format!("{DIM}○ unloaded (0 idle load, primary={primary}){RESET}"),
    };
    let idle_str = if always_on {
        "always-on".to_string()
    } else if let Some(s) = idle_for {
        format!("{s}s / {idle_limit}s")
    } else if active.is_some() {
        "busy".to_string()
    } else {
        format!("auto-unload @ {idle_limit}s")
    };
    let gaming_str = if gaming {
        format!("{YELLOW}GAMING PAUSE{RESET}")
    } else {
        format!("{GREEN}ok{RESET}")
    };
    out.push_str(&format!(
        "│ Active Model: {model_line}   Reqs: {BOLD}{active_reqs}{RESET}   Idle: {CYAN}{idle_str}{RESET}   Gaming: {gaming_str}\n"
    ));
    if let Some(op) = active_op {
        out.push_str(&format!("│ Running Task: {YELLOW}{BOLD}{op}{RESET}\n"));
    }

    let ram_bar = render_bar(ram_used, ram_total, 16);
    out.push_str(&format!(
        "│ Host CPU: {BOLD}{cpu_pct:>4.1}%{RESET}   RAM: {ram_bar} ({:.1}/{:.1} GiB)\n",
        ram_used as f64 / 1024.0,
        ram_total as f64 / 1024.0
    ));
    if let Some(gpus) = ps["gpus"].as_array() {
        for g in gpus {
            let name = g["name"].as_str().unwrap_or("GPU");
            let used = g["vram_used_mib"].as_u64().unwrap_or(0);
            let total = g["vram_total_mib"].as_u64().unwrap_or(0);
            let util = g["gpu_util_pct"]
                .as_u64()
                .map(|u| format!("{u}%"))
                .unwrap_or_else(|| "-".into());
            let temp = g["temp_c"]
                .as_u64()
                .map(|t| format!("{t}°C"))
                .unwrap_or_else(|| "-".into());
            out.push_str(&format!(
                "│ GPU {}: {}   VRAM: {} ({used}/{total} MiB)   Util: {BOLD}{util}{RESET}  Temp: {temp}\n",
                g["index"].as_u64().unwrap_or(0),
                truncate_str(name, 26),
                render_bar(used, total, 14),
            ));
        }
    }
    out.push_str(&format!("{DIM}╰{}{RESET}\n", "─".repeat(w.saturating_sub(1))));

    out.push_str(&format!(
        "{DIM}{:<8} {:<16} {:<14} {:<22} {:>6} {:>9} {:>9} {:>6}{RESET}\n",
        "PID", "PROCESS", "ROLE", "MODEL", "PORT", "RSS", "VRAM", "CPU%"
    ));
    if let Some(procs) = ps["processes"].as_array() {
        if procs.is_empty() {
            out.push_str(&format!("{DIM}(no active engine processes){RESET}\n"));
        }
        for p in procs {
            let pid = p["pid"].as_u64().unwrap_or(0);
            let name = p["name"].as_str().unwrap_or("");
            let role = p["role"].as_str().unwrap_or("");
            let model = p["model_id"].as_str().unwrap_or("-");
            let port = p["port"]
                .as_u64()
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".into());
            let rss = format_size(p["rss_mib"].as_u64().unwrap_or(0) as f64);
            let vram = p["vram_mib"]
                .as_u64()
                .filter(|&v| v > 0)
                .map(|v| format!("{v} MiB"))
                .unwrap_or_else(|| "-".into());
            let pcpu = p["cpu_pct"].as_f64().unwrap_or(0.0);
            let role_col = match role {
                "daemon" => CYAN,
                "ram-fast-slot" => YELLOW,
                _ => GREEN,
            };
            out.push_str(&format!(
                "{:<8} {:<16} {role_col}{:<14}{RESET} {:<22} {:>6} {:>9} {:>9} {:>5.1}%\n",
                pid,
                truncate_str(name, 16),
                truncate_str(role, 14),
                truncate_str(model, 22),
                port,
                rss,
                vram,
                pcpu
            ));
        }
    }
    out
}

pub async fn run_ps(config: &EngineConfig, watch: bool, as_json: bool) -> Result<()> {
    if !watch {
        let ps = fetch_live_ps(config).await?;
        if as_json {
            println!("{}", serde_json::to_string_pretty(&ps)?);
        } else {
            let (cols, _) = terminal_size();
            print!("{}", render_ps_text(&ps, cols));
        }
        return Ok(());
    }

    let is_tty = io::stdout().is_terminal() && !as_json;
    let _term = if is_tty {
        Some(TerminalGuard::enter()?)
    } else {
        None
    };

    let mut key_buf = [0u8; 32];
    loop {
        let ps = fetch_live_ps(config).await?;
        if as_json {
            println!("{}", serde_json::to_string(&ps)?);
        } else {
            let (cols, _) = terminal_size();
            let mut stdout = io::stdout().lock();
            if is_tty {
                write!(stdout, "\x1b[H")?;
            }
            write!(stdout, "{}", render_ps_text(&ps, cols))?;
            if is_tty {
                write!(stdout, "\n{DIM}Live refresh every 1s — press q or Ctrl-C to exit{RESET}\x1b[J")?;
            }
            stdout.flush()?;
        }

        let wait_until = Instant::now() + Duration::from_secs(1);
        while Instant::now() < wait_until {
            if is_tty {
                for key in poll_keys(&mut key_buf) {
                    if matches!(key, KeyAction::Quit) {
                        return Ok(());
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

#[derive(Clone, Debug)]
struct LiveLine {
    ts: String,
    kind: String,
    model: Option<String>,
    detail: String,
}

impl LiveLine {
    fn from_value(v: &Value) -> Self {
        Self {
            ts: v["ts"].as_str().unwrap_or("--:--:--").to_string(),
            kind: v["kind"].as_str().unwrap_or("INFO").to_string(),
            model: v["model"].as_str().map(str::to_string),
            detail: v["detail"].as_str().unwrap_or("").to_string(),
        }
    }

    fn render(&self, max_width: usize) -> String {
        let color = match self.kind.as_str() {
            "LOAD" | "PRIMARY" => GREEN,
            "REQ" | "STREAM" | "EMBED" | "IMAGE" | "ONNX" => CYAN,
            "EPHEMERAL" | "THINK" | "INSPECT" | "DELEGATE" => MAGENTA,
            "DONE" => BLUE,
            "UNLOAD" | "IDLE" => YELLOW,
            "GAMING" | "LAG" | "ERR" => RED,
            _ => DIM,
        };
        let model_tag = self
            .model
            .as_deref()
            .map(|m| format!(" {BOLD}{m}{RESET}"))
            .unwrap_or_default();
        let prefix_len = 13 + 10 + self.model.as_deref().map_or(0, |m| m.len() + 1) + 2;
        let detail = truncate_str(&self.detail, max_width.saturating_sub(prefix_len).max(20));
        format!(
            "{DIM}{}{RESET} {color}{:<9}{RESET}{model_tag} {detail}",
            self.ts, self.kind
        )
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum InspectionPhase {
    Idle,
    Running,
    Thinking,
    Outputting,
    Done,
    Error,
}

const MAX_FEED_ITEMS: usize = 30;

#[derive(Clone, Debug)]
enum DebugFeedItem {
    ModelEvent {
        ts: String,
        kind: String,
        model: Option<String>,
        detail: String,
    },
    Turn {
        ts: String,
        model: String,
        phase: InspectionPhase,
        status: String,
        input_md: String,
        thinking_md: String,
        output_md: String,
    },
}

#[derive(Clone, Debug)]
struct LiveInspectionState {
    model: Option<String>,
    phase: InspectionPhase,
    items: VecDeque<DebugFeedItem>,
    show_input: bool,
    show_thinking: bool,
    show_output: bool,
    show_traces: bool,
}

impl Default for LiveInspectionState {
    fn default() -> Self {
        Self {
            model: None,
            phase: InspectionPhase::Idle,
            items: VecDeque::new(),
            show_input: true,
            show_thinking: true,
            show_output: true,
            show_traces: true,
        }
    }
}

impl LiveInspectionState {
    fn clear(&mut self) {
        self.phase = InspectionPhase::Idle;
        self.items.clear();
    }

    fn to_json(&self, ps: Option<&Value>, raw_events: &[Value], started_at: &str) -> Value {
        let active_model = ps
            .and_then(|v| v.get("active_model"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| self.model.clone());
        let items_json: Vec<Value> = self
            .items
            .iter()
            .map(|item| match item {
                DebugFeedItem::ModelEvent {
                    ts,
                    kind,
                    model,
                    detail,
                } => json!({
                    "type": "model_event",
                    "ts": ts,
                    "kind": kind,
                    "model": model,
                    "detail": detail,
                }),
                DebugFeedItem::Turn {
                    ts,
                    model,
                    phase,
                    status,
                    input_md,
                    thinking_md,
                    output_md,
                } => json!({
                    "type": "turn",
                    "ts": ts,
                    "model": model,
                    "phase": format!("{phase:?}").to_lowercase(),
                    "status": status,
                    "input": input_md,
                    "thinking": thinking_md,
                    "output": output_md,
                }),
            })
            .collect();
        json!({
            "started_at": started_at,
            "updated_at": chrono::Local::now().to_rfc3339(),
            "active_model": active_model,
            "items": items_json,
            "raw_events": raw_events,
        })
    }

    fn push_item(&mut self, item: DebugFeedItem) {
        if self.items.len() >= MAX_FEED_ITEMS {
            self.items.pop_front();
        }
        self.items.push_back(item);
    }

    fn latest_turn_mut(&mut self, model: Option<&str>) -> Option<&mut DebugFeedItem> {
        self.items.iter_mut().rev().find(|item| match item {
            DebugFeedItem::Turn { model: m, .. } => model.is_none_or(|req_m| req_m == m),
            DebugFeedItem::ModelEvent { .. } => false,
        })
    }

    fn ensure_latest_turn(&mut self, ts: &str, model: Option<&str>) -> &mut DebugFeedItem {
        let has_match = self.items.iter().rev().any(|item| match item {
            DebugFeedItem::Turn { model: m, .. } => model.is_none_or(|req_m| req_m == m),
            DebugFeedItem::ModelEvent { .. } => false,
        });
        if !has_match {
            self.push_item(DebugFeedItem::Turn {
                ts: ts.to_string(),
                model: model
                    .or(self.model.as_deref())
                    .unwrap_or("unknown")
                    .to_string(),
                phase: InspectionPhase::Running,
                status: String::new(),
                input_md: String::new(),
                thinking_md: String::new(),
                output_md: String::new(),
            });
        }
        self.latest_turn_mut(model).expect("turn just inserted")
    }

    fn apply_event(&mut self, data: &Value) {
        let ts = data["ts"].as_str().unwrap_or("--:--:--").to_string();
        let kind = data["kind"].as_str().unwrap_or("INFO");
        let model = data["model"].as_str().map(str::to_string);
        let detail = data["detail"].as_str().unwrap_or("");

        match kind {
            "LOAD" | "PRIMARY" | "UNLOAD" | "DELEGATE" | "RECALL" => {
                if matches!(kind, "LOAD" | "PRIMARY") && model.is_some() {
                    self.model = model.clone();
                } else if kind == "UNLOAD" && model.as_deref() == self.model.as_deref() {
                    self.model = None;
                }
                self.push_item(DebugFeedItem::ModelEvent {
                    ts,
                    kind: kind.to_string(),
                    model,
                    detail: detail.to_string(),
                });
            }
            "INPUT" => {
                if model.is_some() {
                    self.model = model.clone();
                }
                self.phase = InspectionPhase::Running;
                let m_name = model
                    .or_else(|| self.model.clone())
                    .unwrap_or_else(|| "unknown".to_string());
                self.push_item(DebugFeedItem::Turn {
                    ts,
                    model: m_name,
                    phase: InspectionPhase::Running,
                    status: String::new(),
                    input_md: detail.to_string(),
                    thinking_md: String::new(),
                    output_md: String::new(),
                });
            }
            "THINK" => {
                if model.is_some() {
                    self.model = model.clone();
                }
                self.phase = InspectionPhase::Thinking;
                if let DebugFeedItem::Turn {
                    phase, thinking_md, ..
                } = self.ensure_latest_turn(&ts, model.as_deref())
                {
                    *phase = InspectionPhase::Thinking;
                    *thinking_md = detail.to_string();
                }
            }
            "THINK_DELTA" => {
                if model.is_some() {
                    self.model = model.clone();
                }
                self.phase = InspectionPhase::Thinking;
                if let DebugFeedItem::Turn {
                    phase, thinking_md, ..
                } = self.ensure_latest_turn(&ts, model.as_deref())
                {
                    *phase = InspectionPhase::Thinking;
                    thinking_md.push_str(detail);
                }
            }
            "OUT" => {
                if model.is_some() {
                    self.model = model.clone();
                }
                self.phase = InspectionPhase::Outputting;
                if let DebugFeedItem::Turn {
                    phase, output_md, ..
                } = self.ensure_latest_turn(&ts, model.as_deref())
                {
                    *phase = InspectionPhase::Outputting;
                    *output_md = detail.to_string();
                }
            }
            "OUT_DELTA" => {
                if model.is_some() {
                    self.model = model.clone();
                }
                self.phase = InspectionPhase::Outputting;
                if let DebugFeedItem::Turn {
                    phase, output_md, ..
                } = self.ensure_latest_turn(&ts, model.as_deref())
                {
                    *phase = InspectionPhase::Outputting;
                    output_md.push_str(detail);
                }
            }
            "DONE" => {
                if model.is_some() {
                    self.model = model.clone();
                }
                self.phase = InspectionPhase::Done;
                if let Some(DebugFeedItem::Turn { phase, status, .. }) =
                    self.latest_turn_mut(model.as_deref())
                {
                    *phase = InspectionPhase::Done;
                    *status = detail.to_string();
                }
            }
            "ERR" => {
                if model.is_some() {
                    self.model = model.clone();
                }
                self.phase = InspectionPhase::Error;
                if let Some(DebugFeedItem::Turn { phase, status, .. }) =
                    self.latest_turn_mut(model.as_deref())
                {
                    *phase = InspectionPhase::Error;
                    *status = detail.to_string();
                }
                self.push_item(DebugFeedItem::ModelEvent {
                    ts,
                    kind: "ERR".to_string(),
                    model,
                    detail: detail.to_string(),
                });
            }
            _ => {
                if self.model.is_none() && model.is_some() {
                    self.model = model;
                }
            }
        }
    }

    fn render_lines(&self, ps: Option<&Value>, cols: usize) -> Vec<String> {
        let mut lines = Vec::new();
        let loaded_model = ps
            .and_then(|v| v.get("active_model"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let active_model = loaded_model
            .as_deref()
            .or(self.model.as_deref())
            .unwrap_or("none");

        let phase_badge = format_phase_badge(self.phase);
        lines.push(format!(
            "  {BOLD}Active Model:{RESET} {BOLD}{CYAN}{active_model}{RESET}   {phase_badge}"
        ));
        lines.push(String::new());

        if self.items.is_empty() {
            lines.push(format!(
                "  {DIM}Waiting for live model loads and requests...{RESET}"
            ));
            return lines;
        }

        let inner_w = cols.saturating_sub(6).max(24);
        for (idx, item) in self.items.iter().enumerate() {
            if idx > 0 {
                lines.push(String::new());
            }
            match item {
                DebugFeedItem::ModelEvent {
                    ts,
                    kind,
                    model,
                    detail,
                } => {
                    let (color, label) = match kind.as_str() {
                        "LOAD" => (GREEN, "MODEL LOAD"),
                        "PRIMARY" => (CYAN, "PRIMARY"),
                        "UNLOAD" => (YELLOW, "MODEL UNLOAD"),
                        "DELEGATE" => (MAGENTA, "DELEGATE"),
                        "RECALL" => (BLUE, "RECALL"),
                        "ERR" => (RED, "ERROR"),
                        _ => (DIM, kind.as_str()),
                    };
                    if !self.show_traces && kind != "ERR" {
                        continue;
                    }
                    let m_str = model
                        .as_deref()
                        .map(|m| format!(" {BOLD}{m}{RESET}"))
                        .unwrap_or_default();
                    let rule_w = inner_w.min(54);
                    lines.push(format!(
                        "  {color}╭─ {BOLD}{label}{RESET}{m_str}  {DIM}[{ts}]{RESET}"
                    ));
                    if !detail.trim().is_empty() {
                        lines.push(format!(
                            "  {color}│{RESET}  {}",
                            truncate_str(detail, inner_w)
                        ));
                    }
                    lines.push(format!("  {color}╰{}{RESET}", "─".repeat(rule_w)));
                }
                DebugFeedItem::Turn {
                    ts,
                    model,
                    phase,
                    status,
                    input_md,
                    thinking_md,
                    output_md,
                } => {
                    let badge = format_phase_badge(*phase);
                    let status_s = if status.is_empty() {
                        String::new()
                    } else {
                        format!("  {DIM}({status}){RESET}")
                    };
                    lines.push(format!(
                        "  {BOLD}{CYAN}━━━ REQUEST{RESET}  {BOLD}{model}{RESET}  {badge}{status_s}  {DIM}[{ts}]{RESET}"
                    ));
                    lines.push(String::new());
                    render_inspection_section(
                        &mut lines,
                        "1",
                        "INPUT",
                        CYAN,
                        self.show_input,
                        input_md,
                        "(no input yet)",
                        inner_w,
                    );
                    if !thinking_md.trim().is_empty() {
                        lines.push(String::new());
                        render_inspection_section(
                            &mut lines,
                            "2",
                            "THINKING",
                            MAGENTA,
                            self.show_thinking,
                            thinking_md,
                            "(no thinking tokens)",
                            inner_w,
                        );
                    }
                    lines.push(String::new());
                    render_inspection_section(
                        &mut lines,
                        "3",
                        "OUTPUT",
                        GREEN,
                        self.show_output,
                        output_md,
                        "(waiting for output...)",
                        inner_w,
                    );
                }
            }
        }
        lines
    }
}

fn format_phase_badge(phase: InspectionPhase) -> String {
    match phase {
        InspectionPhase::Idle => format!("{DIM}○ IDLE{RESET}"),
        InspectionPhase::Running => format!("{CYAN}{BOLD}● RUNNING{RESET}"),
        InspectionPhase::Thinking => format!("{MAGENTA}{BOLD}● THINKING{RESET}"),
        InspectionPhase::Outputting => format!("{GREEN}{BOLD}● STREAMING OUTPUT{RESET}"),
        InspectionPhase::Done => format!("{BLUE}✓ DONE{RESET}"),
        InspectionPhase::Error => format!("{RED}{BOLD}✗ ERROR{RESET}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_inspection_section(
    out: &mut Vec<String>,
    key_hint: &str,
    title: &str,
    color: &str,
    expanded: bool,
    markdown: &str,
    empty_hint: &str,
    md_width: usize,
) {
    let icon = if expanded { "▾" } else { "▸" };
    let rule_w = md_width.saturating_sub(title.len() + 8).clamp(8, 56);
    out.push(format!(
        "  {color}{BOLD}{icon} [{key_hint}] {title}{RESET} {DIM}{}{RESET}",
        "─".repeat(rule_w)
    ));
    if !expanded {
        return;
    }
    if markdown.trim().is_empty() {
        out.push(format!("  {color}│{RESET}  {DIM}{empty_hint}{RESET}"));
        return;
    }
    for line in render_markdown(markdown, md_width) {
        out.push(format!("  {color}│{RESET}  {line}"));
    }
}

#[derive(Copy, Clone, Debug)]
enum KeyAction {
    Up,
    Down,
    PageUp,
    PageDown,
    Top,
    Bottom,
    ToggleFollow,
    ToggleInput,
    ToggleThinking,
    ToggleOutput,
    ToggleTraces,
    Clear,
    Quit,
}

fn poll_keys(buf: &mut [u8; 32]) -> Vec<KeyAction> {
    let mut actions = Vec::new();
    let fd = io::stdin().as_raw_fd();
    loop {
        let n = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        if n <= 0 {
            break;
        }
        let bytes = &buf[..n as usize];
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'q' | b'Q' | 3 => {
                    actions.push(KeyAction::Quit);
                    i += 1;
                }
                b' ' => {
                    actions.push(KeyAction::ToggleFollow);
                    i += 1;
                }
                b'c' | b'C' => {
                    actions.push(KeyAction::Clear);
                    i += 1;
                }
                b'1' => {
                    actions.push(KeyAction::ToggleInput);
                    i += 1;
                }
                b'2' => {
                    actions.push(KeyAction::ToggleThinking);
                    i += 1;
                }
                b'3' => {
                    actions.push(KeyAction::ToggleOutput);
                    i += 1;
                }
                b't' | b'T' => {
                    actions.push(KeyAction::ToggleTraces);
                    i += 1;
                }
                b'k' => {
                    actions.push(KeyAction::Up);
                    i += 1;
                }
                b'j' => {
                    actions.push(KeyAction::Down);
                    i += 1;
                }
                b'u' => {
                    actions.push(KeyAction::PageUp);
                    i += 1;
                }
                b'd' => {
                    actions.push(KeyAction::PageDown);
                    i += 1;
                }
                b'g' => {
                    actions.push(KeyAction::Top);
                    i += 1;
                }
                b'G' => {
                    actions.push(KeyAction::Bottom);
                    i += 1;
                }
                0x1b => {
                    if i + 2 < bytes.len() && bytes[i + 1] == b'[' {
                        match bytes[i + 2] {
                            b'A' => {
                                actions.push(KeyAction::Up);
                                i += 3;
                                continue;
                            }
                            b'B' => {
                                actions.push(KeyAction::Down);
                                i += 3;
                                continue;
                            }
                            b'5' if i + 3 < bytes.len() && bytes[i + 3] == b'~' => {
                                actions.push(KeyAction::PageUp);
                                i += 4;
                                continue;
                            }
                            b'6' if i + 3 < bytes.len() && bytes[i + 3] == b'~' => {
                                actions.push(KeyAction::PageDown);
                                i += 4;
                                continue;
                            }
                            _ => {}
                        }
                    }
                    if bytes.len() == 1 {
                        actions.push(KeyAction::Quit);
                    }
                    i += 1;
                }
                _ => i += 1,
            }
        }
    }
    actions
}

pub(crate) fn terminal_size() -> (usize, usize) {
    unsafe {
        let mut ws: libc::winsize = std::mem::zeroed();
        if libc::ioctl(io::stdout().as_raw_fd(), libc::TIOCGWINSZ, &mut ws) == 0
            && ws.ws_col > 0
            && ws.ws_row > 0
        {
            return (ws.ws_col as usize, ws.ws_row as usize);
        }
    }
    (100, 30)
}

pub(crate) struct TerminalGuard {
    orig_termios: libc::termios,
    orig_flags: libc::c_int,
    stdin_fd: libc::c_int,
}

impl TerminalGuard {
    pub(crate) fn enter() -> Result<Self> {
        let stdin_fd = io::stdin().as_raw_fd();
        let mut orig_termios: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(stdin_fd, &mut orig_termios) } != 0 {
            bail!("Failed to read terminal attributes");
        }
        let mut raw = orig_termios;
        raw.c_lflag &= !(libc::ICANON | libc::ECHO);
        raw.c_cc[libc::VMIN] = 0;
        raw.c_cc[libc::VTIME] = 0;
        if unsafe { libc::tcsetattr(stdin_fd, libc::TCSANOW, &raw) } != 0 {
            bail!("Failed to set raw terminal mode");
        }
        let orig_flags = unsafe { libc::fcntl(stdin_fd, libc::F_GETFL) };
        if orig_flags >= 0 {
            unsafe { libc::fcntl(stdin_fd, libc::F_SETFL, orig_flags | libc::O_NONBLOCK) };
        }
        let mut stdout = io::stdout();
        let _ = write!(stdout, "\x1b[?1049h\x1b[?25l");
        let _ = stdout.flush();
        Ok(Self {
            orig_termios,
            orig_flags,
            stdin_fd,
        })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        unsafe {
            libc::tcsetattr(self.stdin_fd, libc::TCSANOW, &self.orig_termios);
            if self.orig_flags >= 0 {
                libc::fcntl(self.stdin_fd, libc::F_SETFL, self.orig_flags);
            }
        }
        let mut stdout = io::stdout();
        let _ = write!(stdout, "\x1b[?25h\x1b[?1049l");
        let _ = stdout.flush();
    }
}

fn render_loaded_model_header(snapshot: Option<&Value>, cols: usize) -> String {
    let w = cols.clamp(40, 120);
    let line = if let Some(ps) = snapshot {
        let active = ps["active_model"].as_str();
        let active_op = ps["active_op"].as_str();
        let model_part = match active {
            Some(m) => format!("{GREEN}{BOLD}● {m}{RESET}"),
            None => format!("{DIM}○ none (unloaded){RESET}"),
        };
        let op_part = active_op
            .map(|op| format!("   {YELLOW}{op}{RESET}"))
            .unwrap_or_default();
        format!("{BOLD}{CYAN}Loaded Model:{RESET} {model_part}{op_part}")
    } else {
        format!("{YELLOW}Connecting to live stream...{RESET}")
    };
    format!("{line}\x1b[K\r\n{DIM}{}{RESET}", "─".repeat(w))
}

fn draw_debug_tui(
    snapshot: Option<&Value>,
    rendered_body: &[String],
    scroll_offset: usize,
    auto_follow: bool,
) -> io::Result<()> {
    let (cols, rows) = terminal_size();
    let mut out = io::stdout().lock();
    write!(out, "\x1b[H")?;

    let header = render_loaded_model_header(snapshot, cols);
    let header_lines = 2usize;
    write!(out, "{header}\x1b[K\r\n")?;

    let footer_lines = 2usize;
    let body_rows = rows
        .saturating_sub(header_lines + footer_lines)
        .max(4);
    let total = rendered_body.len();
    let max_scroll = total.saturating_sub(body_rows);
    let effective_scroll = if auto_follow {
        max_scroll
    } else {
        scroll_offset.min(max_scroll)
    };

    let end = (effective_scroll + body_rows).min(total);
    for line in &rendered_body[effective_scroll..end] {
        write!(out, "{line}\x1b[K\r\n")?;
    }
    for _ in (end - effective_scroll)..body_rows {
        write!(out, "\x1b[K\r\n")?;
    }

    let follow_badge = if auto_follow {
        format!("{GREEN}FOLLOW{RESET}")
    } else {
        format!("{YELLOW}PAUSED ({}/{}){RESET}", effective_scroll + 1, total.max(1))
    };
    write!(
        out,
        "{DIM}──────────────────────────────────────────────────────────────────{RESET}\r\n"
    )?;
    write!(
        out,
        "[{follow_badge}]  {BOLD}↑/↓{RESET} scroll  {BOLD}PgUp/PgDn{RESET} page  {BOLD}g/G{RESET} top/live  {BOLD}1/2/3/t{RESET} sections  {BOLD}Space{RESET} pause  {BOLD}c{RESET} clear  {BOLD}q{RESET} quit\x1b[K\x1b[J"
    )?;
    out.flush()
}

fn print_non_tui_event(data: &Value, prev_kind: &mut String) {
    let kind = data["kind"].as_str().unwrap_or("INFO");
    let model = data["model"].as_str().unwrap_or("-");
    let detail = data["detail"].as_str().unwrap_or("");
    match kind {
        "INPUT" => {
            println!("\n=== INPUT [{model}] ===");
            for l in render_markdown(detail, 100) {
                println!("{l}");
            }
            *prev_kind = kind.to_string();
        }
        "THINK" => {
            println!("\n=== THINKING [{model}] ===");
            for l in render_markdown(detail, 100) {
                println!("{l}");
            }
            *prev_kind = kind.to_string();
        }
        "THINK_DELTA" => {
            if prev_kind != "THINK_DELTA" {
                println!("\n=== THINKING [{model}] ===");
                *prev_kind = kind.to_string();
            }
            print!("{detail}");
            let _ = io::stdout().flush();
        }
        "OUT" => {
            println!("\n=== OUTPUT [{model}] ===");
            for l in render_markdown(detail, 100) {
                println!("{l}");
            }
            *prev_kind = kind.to_string();
        }
        "OUT_DELTA" => {
            if prev_kind != "OUT_DELTA" {
                if prev_kind == "THINK_DELTA" {
                    println!();
                }
                println!("\n=== OUTPUT [{model}] ===");
                *prev_kind = kind.to_string();
            }
            print!("{detail}");
            let _ = io::stdout().flush();
        }
        "LOAD" | "PRIMARY" | "UNLOAD" | "ERR" => {
            if prev_kind == "THINK_DELTA" || prev_kind == "OUT_DELTA" {
                println!();
            }
            println!("{}", LiveLine::from_value(data).render(140));
            *prev_kind = kind.to_string();
        }
        _ => {}
    }
}

fn write_debug_json(
    path: &Path,
    state: &LiveInspectionState,
    ps: Option<&Value>,
    raw_events: &[Value],
    started_at: &str,
) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(text) = serde_json::to_string_pretty(&state.to_json(ps, raw_events, started_at)) {
        let _ = std::fs::write(path, format!("{text}\n"));
    }
}

async fn run_debug_unix_sock(
    sock_path: &Path,
    no_tui: bool,
    output_json: Option<&Path>,
) -> Result<()> {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixStream;
    let stream = UnixStream::connect(sock_path)
        .await
        .with_context(|| format!("Failed to connect to {}", sock_path.display()))?;
    let (reader, mut writer) = stream.into_split();
    writer.write_all(b"{\"action\":\"debug_stream\"}\n").await?;

    let interactive = io::stdout().is_terminal() && !no_tui;
    let _guard = if interactive {
        Some(TerminalGuard::enter()?)
    } else {
        None
    };
    let mut state = LiveInspectionState::default();
    let mut latest_ps: Option<Value> = None;
    let mut raw_events: Vec<Value> = Vec::new();
    let started_at = chrono::Local::now().to_rfc3339();
    let mut scroll_offset = 0usize;
    let mut auto_follow = true;
    let mut key_buf = [0u8; 32];
    let mut dirty = true;
    let mut prev_non_tui_kind = String::new();

    if !interactive {
        println!(
            "Connected to live internal inspector {} (zero past history, zero disk store). Press Ctrl-C to stop.",
            sock_path.display()
        );
    }

    let mut lines = BufReader::new(reader).lines();
    let mut cached_body: Vec<String> = Vec::new();
    let mut last_cols: usize = 0;
    loop {
        if interactive {
            let (cols, rows) = terminal_size();
            if cols != last_cols {
                dirty = true;
                last_cols = cols;
            }
            if dirty {
                cached_body = state.render_lines(latest_ps.as_ref(), cols);
            }
            let header_est = 2usize;
            let body_rows = rows.saturating_sub(header_est + 2).max(4);
            let max_scroll = cached_body.len().saturating_sub(body_rows);
            for act in poll_keys(&mut key_buf) {
                dirty = true;
                if apply_debug_key_action(
                    act,
                    &mut state,
                    &mut scroll_offset,
                    &mut auto_follow,
                    max_scroll,
                    body_rows,
                ) {
                    if let Some(out_path) = output_json {
                        write_debug_json(
                            out_path,
                            &state,
                            latest_ps.as_ref(),
                            &raw_events,
                            &started_at,
                        );
                    }
                    return Ok(());
                }
            }
            if dirty {
                cached_body = state.render_lines(latest_ps.as_ref(), cols);
                draw_debug_tui(latest_ps.as_ref(), &cached_body, scroll_offset, auto_follow)?;
                dirty = false;
            }
        }
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            line_res = lines.next_line() => {
                match line_res? {
                    Some(line) => {
                        if let Ok(ev) = serde_json::from_str::<Value>(&line) {
                            let kind = ev.get("event").and_then(Value::as_str).unwrap_or("");
                            if let Some(data) = ev.get("data") {
                                if kind == "tick" {
                                    latest_ps = Some(data.clone());
                                    dirty = true;
                                } else if kind == "trace" {
                                    if !interactive {
                                        print_non_tui_event(data, &mut prev_non_tui_kind);
                                    }
                                    state.apply_event(data);
                                    if output_json.is_some() {
                                        raw_events.push(data.clone());
                                        let ev_kind = data["kind"].as_str().unwrap_or("");
                                        if matches!(ev_kind, "LOAD" | "UNLOAD" | "INPUT" | "DONE" | "ERR")
                                            && let Some(out_path) = output_json
                                        {
                                            write_debug_json(
                                                out_path,
                                                &state,
                                                latest_ps.as_ref(),
                                                &raw_events,
                                                &started_at,
                                            );
                                        }
                                    }
                                    dirty = true;
                                }
                            }
                        }
                    }
                    None => break,
                }
            }
            _ = tokio::time::sleep(Duration::from_millis(40)) => {}
        }
    }
    if let Some(out_path) = output_json {
        write_debug_json(
            out_path,
            &state,
            latest_ps.as_ref(),
            &raw_events,
            &started_at,
        );
    }
    Ok(())
}

fn apply_debug_key_action(
    act: KeyAction,
    state: &mut LiveInspectionState,
    scroll_offset: &mut usize,
    auto_follow: &mut bool,
    max_scroll: usize,
    body_rows: usize,
) -> bool {
    match act {
        KeyAction::Quit => return true,
        KeyAction::Up => {
            if *auto_follow {
                *scroll_offset = max_scroll;
                *auto_follow = false;
            }
            *scroll_offset = scroll_offset.saturating_sub(1);
        }
        KeyAction::Down => {
            if !*auto_follow {
                *scroll_offset = (*scroll_offset + 1).min(max_scroll);
                if *scroll_offset >= max_scroll {
                    *auto_follow = true;
                }
            }
        }
        KeyAction::PageUp => {
            if *auto_follow {
                *scroll_offset = max_scroll;
                *auto_follow = false;
            }
            *scroll_offset = scroll_offset.saturating_sub((body_rows / 2).max(1));
        }
        KeyAction::PageDown => {
            if !*auto_follow {
                *scroll_offset = (*scroll_offset + (body_rows / 2).max(1)).min(max_scroll);
                if *scroll_offset >= max_scroll {
                    *auto_follow = true;
                }
            }
        }
        KeyAction::Top => {
            *auto_follow = false;
            *scroll_offset = 0;
        }
        KeyAction::Bottom => {
            *auto_follow = true;
            *scroll_offset = max_scroll;
        }
        KeyAction::ToggleFollow => {
            *auto_follow = !*auto_follow;
            *scroll_offset = max_scroll;
        }
        KeyAction::ToggleInput => state.show_input = !state.show_input,
        KeyAction::ToggleThinking => state.show_thinking = !state.show_thinking,
        KeyAction::ToggleOutput => state.show_output = !state.show_output,
        KeyAction::ToggleTraces => state.show_traces = !state.show_traces,
        KeyAction::Clear => {
            state.clear();
            *scroll_offset = 0;
            *auto_follow = true;
        }
    }
    false
}

pub async fn run_debug(
    config: &EngineConfig,
    no_tui: bool,
    output_json: Option<&Path>,
) -> Result<()> {
    let sock_path = config.data_dir.join("brain.sock");
    run_debug_unix_sock(&sock_path, no_tui, output_json).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspection_state_tracks_live_turn_and_resets_on_new_input() {
        let mut st = LiveInspectionState::default();
        st.apply_event(&json!({
            "ts": "12:00:00.000",
            "kind": "LOAD",
            "model": "qwen3_vl_8b_thinking",
            "detail": "gpu_partial port=18081"
        }));
        st.apply_event(&json!({
            "ts": "12:00:00.100",
            "kind": "INPUT",
            "model": "qwen3_vl_8b_thinking",
            "detail": "### user\nExplain **Rust**"
        }));
        assert_eq!(st.model.as_deref(), Some("qwen3_vl_8b_thinking"));
        assert_eq!(st.phase, InspectionPhase::Running);

        st.apply_event(&json!({
            "ts": "12:00:00.200",
            "kind": "THINK_DELTA",
            "model": "qwen3_vl_8b_thinking",
            "detail": "Let me think..."
        }));
        assert_eq!(st.phase, InspectionPhase::Thinking);

        st.apply_event(&json!({
            "ts": "12:00:00.300",
            "kind": "OUT_DELTA",
            "model": "qwen3_vl_8b_thinking",
            "detail": "Rust is a systems language."
        }));
        assert_eq!(st.phase, InspectionPhase::Outputting);

        st.apply_event(&json!({
            "ts": "12:00:00.400",
            "kind": "DONE",
            "model": "qwen3_vl_8b_thinking",
            "detail": "stream 300ms tokens=12"
        }));
        assert_eq!(st.phase, InspectionPhase::Done);

        // New model load + new INPUT appends to live flow log so user sees model changes
        st.apply_event(&json!({
            "ts": "12:00:01.000",
            "kind": "LOAD",
            "model": "qwen3_vl_4b_primary",
            "detail": "gpu port=18081"
        }));
        st.apply_event(&json!({
            "ts": "12:00:01.100",
            "kind": "INPUT",
            "model": "qwen3_vl_4b_primary",
            "detail": "### user\nNext question"
        }));
        assert_eq!(st.model.as_deref(), Some("qwen3_vl_4b_primary"));
        assert_eq!(st.items.len(), 4);
        let rendered = st.render_lines(None, 80).join("\n");
        assert!(rendered.contains("MODEL LOAD"));
        assert!(rendered.contains("Explain"));
        assert!(rendered.contains("Let me think..."));
        assert!(rendered.contains("Next question"));

        let dumped = st.to_json(None, &[], "2026-12-31T00:00:00Z");
        assert_eq!(dumped["items"].as_array().unwrap().len(), 4);
        assert_eq!(dumped["items"][0]["type"], "model_event");
        assert_eq!(dumped["items"][1]["type"], "turn");
        assert_eq!(dumped["items"][1]["thinking"], "Let me think...");
    }
}
