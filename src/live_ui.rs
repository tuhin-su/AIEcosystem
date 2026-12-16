use crate::config::EngineConfig;
use crate::hardware::HardwareProfile;
use crate::runtime::ModelSupervisor;
use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{self, IsTerminal, Write};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::time::{Duration, Instant};

const MAX_LIVE_EVENTS: usize = 2000;

const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const CYAN: &str = "\x1b[36m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";
const MAGENTA: &str = "\x1b[35m";
const BLUE: &str = "\x1b[34m";

fn base_url(config: &EngineConfig) -> String {
    format!("http://{}", config.api.http_bind)
}

fn read_existing_token(config: &EngineConfig) -> Option<String> {
    if let Ok(tok) = std::env::var("AIECO_API_TOKEN") {
        let t = tok.trim().to_string();
        if !t.is_empty() {
            return Some(t);
        }
    }
    std::fs::read_to_string(&config.api.token_file)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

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

async fn fetch_live_ps(client: &Client, config: &EngineConfig, token: &str) -> Result<Value> {
    let sock_path = config.data_dir.join("brain.sock");
    if !config.api.enabled && sock_path.exists() {
        return fetch_live_ps_from_unix_sock(&sock_path).await;
    }
    let url = format!("{}/v1/ps", base_url(config));
    match client
        .get(&url)
        .bearer_auth(token)
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        Ok(resp) => {
            if !resp.status().is_success() {
                bail!("GET /v1/ps returned {}", resp.status());
            }
            Ok(resp.json().await?)
        }
        Err(http_err) => {
            if sock_path.exists() {
                return fetch_live_ps_from_unix_sock(&sock_path).await;
            }
            Err(http_err).with_context(|| format!("Daemon not reachable at {}", config.api.http_bind))
        }
    }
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
    let token = read_existing_token(config);
    let client = Client::new();
    let live_ps = fetch_live_ps(&client, config, token.as_deref().unwrap_or(""))
        .await
        .ok();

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
        if config.api.enabled {
            format!("{GREEN}● live{RESET} ({})", config.api.http_bind)
        } else {
            format!("{GREEN}● live{RESET} (brain.sock headless)")
        }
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
    let token = read_existing_token(config)
        .context("Missing API token; ensure the AIEcosystem daemon has been initialized.")?;
    let client = Client::new();
    if !watch {
        let ps = fetch_live_ps(&client, config, &token).await?;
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
        let ps = fetch_live_ps(&client, config, &token).await?;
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
            "EPHEMERAL" => MAGENTA,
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

#[derive(Copy, Clone, Debug)]
enum KeyAction {
    Up,
    Down,
    PageUp,
    PageDown,
    Top,
    Bottom,
    ToggleFollow,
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

fn draw_debug_tui(
    snapshot: Option<&Value>,
    events: &VecDeque<LiveLine>,
    scroll_offset: usize,
    auto_follow: bool,
) -> io::Result<()> {
    let (cols, rows) = terminal_size();
    let mut out = io::stdout().lock();
    write!(out, "\x1b[H")?;

    let header_lines = if let Some(ps) = snapshot {
        let rendered = render_ps_text(ps, cols);
        let lines: Vec<&str> = rendered.lines().collect();
        let count = lines.len();
        for l in lines {
            writeln!(out, "{l}\x1b[K")?;
        }
        count
    } else {
        writeln!(out, "{YELLOW}Connecting to live stream...{RESET}")?;
        1
    };

    let footer_lines = 2usize;
    let feed_title_lines = 1usize;
    let body_rows = rows
        .saturating_sub(header_lines + feed_title_lines + footer_lines)
        .max(4);
    let total = events.len();
    let max_scroll = total.saturating_sub(body_rows);
    let effective_scroll = if auto_follow {
        max_scroll
    } else {
        scroll_offset.min(max_scroll)
    };

    writeln!(
        out,
        "{BOLD}{MAGENTA}Live Activity Feed{RESET} {DIM}(live-only, zero disk store — {} events){RESET}\x1b[K",
        total
    )?;

    if total == 0 {
        writeln!(
            out,
            "{DIM}  Waiting for live events (requests, model loads, unloads, ONNX, image gen)...{RESET}\x1b[K"
        )?;
        for _ in 1..body_rows {
            writeln!(out, "\x1b[K")?;
        }
    } else {
        let end = (effective_scroll + body_rows).min(total);
        for idx in effective_scroll..end {
            writeln!(out, "{}\x1b[K", events[idx].render(cols))?;
        }
        for _ in (end - effective_scroll)..body_rows {
            writeln!(out, "\x1b[K")?;
        }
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
        "[{follow_badge}]  {BOLD}↑/↓{RESET} scroll  {BOLD}PgUp/PgDn{RESET} page  {BOLD}g/G{RESET} top/live  {BOLD}Space{RESET} pause  {BOLD}c{RESET} clear  {BOLD}q{RESET} quit\x1b[K\x1b[J"
    )?;
    out.flush()
}

async fn run_debug_unix_sock(sock_path: &Path, no_tui: bool) -> Result<()> {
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
    let mut events: VecDeque<LiveLine> = VecDeque::new();
    let mut latest_ps: Option<Value> = None;
    let mut scroll_offset = 0usize;
    let mut auto_follow = true;
    let mut key_buf = [0u8; 32];
    let mut dirty = true;

    if !interactive {
        println!(
            "Connected to live stream {} (no past history, no disk store). Press Ctrl-C to stop.",
            sock_path.display()
        );
    }

    let mut lines = BufReader::new(reader).lines();
    loop {
        if interactive {
            let (cols, rows) = terminal_size();
            let header_est = latest_ps
                .as_ref()
                .map_or(2, |ps| render_ps_text(ps, cols).lines().count());
            let body_rows = rows.saturating_sub(header_est + 3).max(4);
            let max_scroll = events.len().saturating_sub(body_rows);
            for act in poll_keys(&mut key_buf) {
                dirty = true;
                if apply_debug_key_action(
                    act,
                    &mut events,
                    &mut scroll_offset,
                    &mut auto_follow,
                    max_scroll,
                    body_rows,
                ) {
                    return Ok(());
                }
            }
            if dirty {
                draw_debug_tui(latest_ps.as_ref(), &events, scroll_offset, auto_follow)?;
                dirty = false;
            }
        }
        tokio::select! {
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
                                    let line_ev = LiveLine::from_value(data);
                                    if !interactive {
                                        println!("{}", line_ev.render(140));
                                    }
                                    if events.len() >= MAX_LIVE_EVENTS {
                                        events.pop_front();
                                        scroll_offset = scroll_offset.saturating_sub(1);
                                    }
                                    events.push_back(line_ev);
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
    Ok(())
}

fn apply_debug_key_action(
    act: KeyAction,
    events: &mut VecDeque<LiveLine>,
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
        KeyAction::Clear => {
            events.clear();
            *scroll_offset = 0;
            *auto_follow = true;
        }
    }
    false
}

pub async fn run_debug(config: &EngineConfig, no_tui: bool) -> Result<()> {
    let sock_path = config.data_dir.join("brain.sock");
    if !config.api.enabled && sock_path.exists() {
        return run_debug_unix_sock(&sock_path, no_tui).await;
    }
    let token = read_existing_token(config)
        .context("Missing API token; ensure the AIEcosystem daemon has been initialized.")?;
    let url = format!("{}/v1/debug/stream", base_url(config));
    let client = Client::new();
    let mut resp = match client
        .get(&url)
        .bearer_auth(&token)
        .header("Accept", "text/event-stream")
        .send()
        .await
    {
        Ok(r) => r,
        Err(http_err) => {
            if sock_path.exists() {
                return run_debug_unix_sock(&sock_path, no_tui).await;
            }
            return Err(http_err).with_context(|| format!("Daemon not reachable at {}", config.api.http_bind));
        }
    };
    if !resp.status().is_success() {
        bail!("GET /v1/debug/stream returned {}", resp.status());
    }

    let interactive = io::stdout().is_terminal() && !no_tui;
    let _guard = if interactive {
        Some(TerminalGuard::enter()?)
    } else {
        None
    };

    let mut events: VecDeque<LiveLine> = VecDeque::new();
    let mut latest_ps: Option<Value> = None;
    let mut scroll_offset = 0usize;
    let mut auto_follow = true;
    let mut sse_buf = String::new();
    let mut cur_event = String::new();
    let mut cur_data = String::new();
    let mut key_buf = [0u8; 32];

    if !interactive {
        println!("Connected to live stream {url} (no past history, no disk store). Press Ctrl-C to stop.");
    }

    let mut dirty = true;
    loop {
        if interactive {
            let (cols, rows) = terminal_size();
            let header_est = latest_ps
                .as_ref()
                .map_or(2, |ps| render_ps_text(ps, cols).lines().count());
            let body_rows = rows.saturating_sub(header_est + 3).max(4);
            let max_scroll = events.len().saturating_sub(body_rows);
            for act in poll_keys(&mut key_buf) {
                dirty = true;
                if apply_debug_key_action(
                    act,
                    &mut events,
                    &mut scroll_offset,
                    &mut auto_follow,
                    max_scroll,
                    body_rows,
                ) {
                    return Ok(());
                }
            }
            if dirty {
                draw_debug_tui(latest_ps.as_ref(), &events, scroll_offset, auto_follow)?;
                dirty = false;
            }
        }

        tokio::select! {
            chunk = resp.chunk() => {
                match chunk? {
                    Some(bytes) => {
                        sse_buf.push_str(&String::from_utf8_lossy(&bytes));
                        while let Some(pos) = sse_buf.find('\n') {
                            let line = sse_buf[..pos].trim_end_matches('\r').to_string();
                            sse_buf.drain(..=pos);
                            if line.is_empty() {
                                if !cur_data.is_empty() {
                                    if let Ok(val) = serde_json::from_str::<Value>(&cur_data) {
                                        if cur_event == "tick" {
                                            latest_ps = Some(val);
                                            dirty = true;
                                        } else if cur_event == "trace" {
                                            let ev = LiveLine::from_value(&val);
                                            if !interactive {
                                                println!("{}", ev.render(140));
                                            }
                                            if events.len() >= MAX_LIVE_EVENTS {
                                                events.pop_front();
                                                scroll_offset = scroll_offset.saturating_sub(1);
                                            }
                                            events.push_back(ev);
                                            dirty = true;
                                        }
                                    }
                                    cur_event.clear();
                                    cur_data.clear();
                                }
                            } else if let Some(ev) = line.strip_prefix("event:") {
                                cur_event = ev.trim().to_string();
                            } else if let Some(data) = line.strip_prefix("data:") {
                                if !cur_data.is_empty() {
                                    cur_data.push('\n');
                                }
                                cur_data.push_str(data.trim_start());
                            }
                        }
                    }
                    None => break,
                }
            }
            _ = tokio::time::sleep(Duration::from_millis(40)) => {}
        }
    }
    Ok(())
}
