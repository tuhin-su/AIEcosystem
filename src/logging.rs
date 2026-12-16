use crate::config::{LogConfig, LogLevel};
use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::fmt::Write as FmtWrite;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Metadata, Subscriber};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::{Context as LayerContext, Layer};
use tracing_subscriber::prelude::*;

static GLOBAL_LEVEL_GATE: AtomicU8 = AtomicU8::new(0);
static GLOBAL_CONSOLE_ALLOWED: AtomicBool = AtomicBool::new(true);
static PROCESS_LOGGER: OnceLock<Mutex<Option<Arc<AiecoLogger>>>> = OnceLock::new();
static TRACING_INSTALLED: AtomicBool = AtomicBool::new(false);

impl LogSink {
    fn new(config: &LogConfig) -> Self {
        let path = config.log_file_path();
        Self {
            config: config.clone(),
            path,
            writer: None,
            current_size: 0,
        }
    }

    fn ensure_open(&mut self) -> Result<()> {
        if self.writer.is_some() {
            return Ok(());
        }
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create log directory {}", parent.display())
            })?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .with_context(|| format!("Failed to open log file {}", self.path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&self.path, fs::Permissions::from_mode(0o640));
        }
        self.current_size = file.metadata().map(|m| m.len()).unwrap_or(0);
        self.writer = Some(BufWriter::new(file));
        Ok(())
    }

    fn rotate_if_needed(&mut self, incoming_bytes: usize) -> Result<()> {
        let max_bytes = self.config.max_size_mib.max(1).saturating_mul(1024 * 1024);
        if self.current_size.saturating_add(incoming_bytes as u64) <= max_bytes {
            return Ok(());
        }
        if let Some(w) = self.writer.as_mut() {
            w.flush()?;
        }
        self.writer = None;
        let max_files = self.config.max_files.max(1);
        for idx in (1..=max_files).rev() {
            let candidate = rotated_path(&self.path, idx);
            if idx == max_files {
                let _ = fs::remove_file(&candidate);
            } else if candidate.exists() {
                let next = rotated_path(&self.path, idx + 1);
                let _ = fs::rename(&candidate, &next);
            }
        }
        if self.path.exists() {
            let _ = fs::rename(&self.path, rotated_path(&self.path, 1));
        }
        self.ensure_open()?;
        Ok(())
    }

    fn write_line(&mut self, line: &str) -> Result<()> {
        self.ensure_open()?;
        let _ = self.rotate_if_needed(line.len() + 1);
        if let Some(w) = self.writer.as_mut() {
            w.write_all(line.as_bytes())?;
            w.write_all(b"\n")?;
            w.flush()?;
            self.current_size = self.current_size.saturating_add((line.len() + 1) as u64);
        }
        Ok(())
    }
}

struct LogSink {
    config: LogConfig,
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    current_size: u64,
}

fn rotated_path(base: &Path, idx: usize) -> PathBuf {
    PathBuf::from(format!("{}.{idx}", base.display()))
}

/// Thread-safe runtime logger writing timestamped readable lines to file and optional stderr.
///
/// When logging is disabled in `config.json` (`log.enabled = false`), no instance of
/// `AiecoLogger` is constructed or loaded in memory, and no log files are opened.
pub struct AiecoLogger {
    gate: AtomicU8,
    console: AtomicBool,
    console_allowed: AtomicBool,
    is_global: bool,
    config: Mutex<LogConfig>,
    sink: Mutex<Option<LogSink>>,
    req_seq: AtomicU64,
}

impl AiecoLogger {
    pub fn open(config: LogConfig, console_allowed: bool, is_global: bool) -> Result<Arc<Self>> {
        let sink = if config.enabled {
            Some(LogSink::new(&config))
        } else {
            None
        };
        let lvl = if config.enabled {
            config.level.level_num()
        } else {
            0
        };
        let console = config.console;
        Ok(Arc::new(Self {
            gate: AtomicU8::new(lvl),
            console: AtomicBool::new(console),
            console_allowed: AtomicBool::new(console_allowed),
            is_global,
            config: Mutex::new(config),
            sink: Mutex::new(sink),
            req_seq: AtomicU64::new(1),
        }))
    }

    pub fn update_config(&self, config: LogConfig) -> Result<()> {
        let next_gate = if config.enabled {
            config.level.level_num()
        } else {
            0
        };
        self.gate.store(next_gate, Ordering::SeqCst);
        self.console.store(config.console, Ordering::SeqCst);
        if self.is_global {
            GLOBAL_LEVEL_GATE.store(next_gate, Ordering::SeqCst);
        }
        let mut sink_guard = self.sink.lock().unwrap();
        if !config.enabled {
            *sink_guard = None;
        } else {
            let needs_reopen = sink_guard
                .as_ref()
                .is_none_or(|s| s.path != config.log_file_path());
            if needs_reopen {
                *sink_guard = Some(LogSink::new(&config));
            } else if let Some(s) = sink_guard.as_mut() {
                s.config = config.clone();
            }
        }
        *self.config.lock().unwrap() = config;
        Ok(())
    }

    pub fn config_snapshot(&self) -> LogConfig {
        self.config.lock().unwrap().clone()
    }

    #[inline]
    pub fn level_num(&self) -> u8 {
        self.gate.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.level_num() > 0
    }

    #[inline]
    pub fn is_level_enabled(&self, level: LogLevel) -> bool {
        let gate = self.level_num();
        gate > 0 && level.level_num() <= gate
    }

    pub fn next_req_id(&self) -> u64 {
        self.req_seq.fetch_add(1, Ordering::Relaxed)
    }

    pub fn write_line(&self, level: LogLevel, target: &str, message: &str) {
        if !self.is_level_enabled(level) {
            return;
        }
        let ts = chrono::Local::now().format("%Y-%m-%d %H:%M:%S%.3f");
        let clean_msg = sanitize_single_line(message, 2000);
        let formatted = format!("{ts} [{}] {:<10} | {clean_msg}", level.badge(), target);
        {
            let mut guard = self.sink.lock().unwrap();
            if let Some(sink) = guard.as_mut() {
                let _ = sink.write_line(&formatted);
            }
        }
        if self.console.load(Ordering::Relaxed) && self.console_allowed.load(Ordering::Relaxed) {
            eprintln!("{formatted}");
        }
    }

    pub fn close(&self) {
        self.gate.store(0, Ordering::SeqCst);
        if self.is_global {
            GLOBAL_LEVEL_GATE.store(0, Ordering::SeqCst);
        }
        *self.sink.lock().unwrap() = None;
    }
}

/// Initializes process-wide logging ONLY when `config.enabled` is true.
///
/// When `config.enabled == false`, no subscriber, file writer, or log buffers are loaded.
pub fn init_process_logging(
    config: &LogConfig,
    console_allowed: bool,
) -> Result<Option<Arc<AiecoLogger>>> {
    GLOBAL_CONSOLE_ALLOWED.store(console_allowed, Ordering::SeqCst);
    if !config.enabled {
        GLOBAL_LEVEL_GATE.store(0, Ordering::SeqCst);
        return Ok(None);
    }

    GLOBAL_LEVEL_GATE.store(config.level.level_num(), Ordering::SeqCst);
    let slot = PROCESS_LOGGER.get_or_init(|| Mutex::new(None));
    let logger = {
        let mut guard = slot.lock().unwrap();
        if let Some(existing) = guard.as_ref() {
            existing.update_config(config.clone())?;
            Arc::clone(existing)
        } else {
            let created = AiecoLogger::open(config.clone(), console_allowed, true)?;
            *guard = Some(Arc::clone(&created));
            created
        }
    };

    if !TRACING_INSTALLED.swap(true, Ordering::SeqCst) {
        let layer = AiecoTracingLayer {
            logger: Arc::clone(&logger),
        };
        let env_filter = EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| EnvFilter::new("aiecosystem=trace,warn"));
        let _ = tracing_subscriber::registry()
            .with(env_filter)
            .with(layer)
            .try_init();
    }

    Ok(Some(logger))
}

/// Returns the active process logger if initialized and enabled.
pub fn current_process_logger() -> Option<Arc<AiecoLogger>> {
    PROCESS_LOGGER
        .get()
        .and_then(|slot| slot.lock().ok().and_then(|g| g.clone()))
        .filter(|l| l.is_enabled())
}

pub fn has_process_logger() -> bool {
    PROCESS_LOGGER.get().is_some()
}

/// Synchronizes global logging gate & process logger (if already created) on config hot-reload.
pub fn reload_process_logger(config: &LogConfig) -> Result<Option<Arc<AiecoLogger>>> {
    if !config.enabled {
        GLOBAL_LEVEL_GATE.store(0, Ordering::SeqCst);
        if let Some(slot) = PROCESS_LOGGER.get()
            && let Some(existing) = slot.lock().unwrap().take()
        {
            existing.close();
        }
        return Ok(None);
    }
    if let Some(slot) = PROCESS_LOGGER.get() {
        let mut guard = slot.lock().unwrap();
        if let Some(existing) = guard.as_ref() {
            existing.update_config(config.clone())?;
            return Ok(Some(Arc::clone(existing)));
        }
        let console_allowed = GLOBAL_CONSOLE_ALLOWED.load(Ordering::Relaxed);
        let created = AiecoLogger::open(config.clone(), console_allowed, true)?;
        GLOBAL_LEVEL_GATE.store(config.level.level_num(), Ordering::SeqCst);
        *guard = Some(Arc::clone(&created));
        return Ok(Some(created));
    }
    let console_allowed = GLOBAL_CONSOLE_ALLOWED.load(Ordering::Relaxed);
    Ok(Some(AiecoLogger::open(config.clone(), console_allowed, false)?))
}

/// Reads up to the last `max_lines` entries from the configured log file.
pub fn read_recent_logs(config: &LogConfig, max_lines: usize) -> Result<Vec<String>> {
    let path = config.log_file_path();
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let file = File::open(&path)
        .with_context(|| format!("Failed to read log file {}", path.display()))?;
    let limit = max_lines.clamp(1, 5000);
    let mut ring: VecDeque<String> = VecDeque::with_capacity(limit.min(256));
    for line in BufReader::new(file).lines() {
        let line = line?;
        if ring.len() == limit {
            ring.pop_front();
        }
        ring.push_back(line);
    }
    Ok(ring.into_iter().collect())
}

/// Removes active and rotated log files cleanly.
pub fn clear_logs(config: &LogConfig) -> Result<()> {
    let path = config.log_file_path();
    for idx in 1..=config.max_files.max(1) {
        let rot = rotated_path(&path, idx);
        if rot.exists() {
            let _ = fs::remove_file(rot);
        }
    }
    if path.exists() {
        OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&path)
            .with_context(|| format!("Failed to clear log file {}", path.display()))?;
    }
    if let Some(proc_logger) = current_process_logger()
        && let Ok(mut guard) = proc_logger.sink.lock()
        && guard.as_ref().is_some_and(|s| s.path == path)
        && proc_logger.is_enabled()
    {
        *guard = Some(LogSink::new(config));
    }
    Ok(())
}

/// Correlates a single request across models, showing `request -> model_a -> model_b -> response`.
pub struct FlowTrace {
    logger: Option<Arc<AiecoLogger>>,
    req_id: u64,
    steps: Vec<String>,
    started: Instant,
    finished: bool,
}

impl FlowTrace {
    pub fn disabled() -> Self {
        Self {
            logger: None,
            req_id: 0,
            steps: Vec::new(),
            started: Instant::now(),
            finished: true,
        }
    }

    pub fn start(
        logger: Option<Arc<AiecoLogger>>,
        source: &str,
        entry_model: &str,
        detail: &str,
    ) -> Self {
        let Some(log) = logger.filter(|l| l.is_enabled()) else {
            return Self::disabled();
        };
        let req_id = log.next_req_id();
        if log.is_level_enabled(LogLevel::Info) {
            log.write_line(
                LogLevel::Info,
                "flow",
                &format!("REQ#{req_id:04} request -> {entry_model} (source={source}, {detail})"),
            );
        }
        Self {
            logger: Some(log),
            req_id,
            steps: vec!["request".to_string(), entry_model.to_string()],
            started: Instant::now(),
            finished: false,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.logger.is_some()
    }

    #[inline]
    pub fn is_level_enabled(&self, level: LogLevel) -> bool {
        self.logger
            .as_ref()
            .is_some_and(|l| l.is_level_enabled(level))
    }

    #[inline]
    pub fn req_id(&self) -> u64 {
        self.req_id
    }

    pub fn stage(&self, level: LogLevel, target: &str, detail: impl AsRef<str>) {
        let Some(ref log) = self.logger else {
            return;
        };
        if !log.is_level_enabled(level) {
            return;
        }
        log.write_line(
            level,
            target,
            &format!("REQ#{:04} {}", self.req_id, detail.as_ref()),
        );
    }

    pub fn pass(&mut self, from_model: &str, to_model: &str, detail: impl AsRef<str>) {
        let Some(ref log) = self.logger else {
            return;
        };
        if self.steps.last().map(String::as_str) != Some(from_model) {
            self.steps.push(from_model.to_string());
        }
        self.steps.push(to_model.to_string());
        if log.is_level_enabled(LogLevel::Info) {
            log.write_line(
                LogLevel::Info,
                "route",
                &format!(
                    "REQ#{:04} {from_model} -> {to_model} (pass: {})",
                    self.req_id,
                    detail.as_ref()
                ),
            );
        }
    }

    pub fn return_to(&mut self, from_model: &str, to_model: &str, detail: impl AsRef<str>) {
        let Some(ref log) = self.logger else {
            return;
        };
        if self.steps.last().map(String::as_str) != Some(to_model) {
            self.steps.push(to_model.to_string());
        }
        if log.is_level_enabled(LogLevel::Info) {
            log.write_line(
                LogLevel::Info,
                "route",
                &format!(
                    "REQ#{:04} {from_model} -> {to_model} (return: {})",
                    self.req_id,
                    detail.as_ref()
                ),
            );
        }
    }

    pub fn push_step(&mut self, step: &str) {
        if self.logger.is_none() {
            return;
        }
        if self.steps.last().map(String::as_str) != Some(step) {
            self.steps.push(step.to_string());
        }
    }

    pub fn finish(&mut self, summary: &str) {
        if self.finished {
            return;
        }
        self.finished = true;
        let Some(ref log) = self.logger else {
            return;
        };
        if log.is_level_enabled(LogLevel::Info) {
            let ms = self.started.elapsed().as_millis();
            let timing = format_duration_ms(ms);
            let chain = self.steps.join(" -> ");
            log.write_line(
                LogLevel::Info,
                "flow",
                &format!("REQ#{:04} DONE {chain} -> response ({timing}, {summary})", self.req_id),
            );
        }
    }

    pub fn fail(&mut self, err: &str) {
        if self.finished {
            return;
        }
        self.finished = true;
        let Some(ref log) = self.logger else {
            return;
        };
        if log.is_level_enabled(LogLevel::Error) {
            let ms = self.started.elapsed().as_millis();
            let timing = format_duration_ms(ms);
            let chain = self.steps.join(" -> ");
            log.write_line(
                LogLevel::Error,
                "flow",
                &format!("REQ#{:04} FAILED {chain} ({timing}) -> {err}", self.req_id),
            );
        }
    }
}

fn format_duration_ms(ms: u128) -> String {
    if ms >= 1000 {
        format!("{:.2}s", ms as f64 / 1000.0)
    } else {
        format!("{ms}ms")
    }
}

/// Summarizes text cleanly onto one readable line while redacting base64 payloads and secrets.
pub fn sanitize_single_line(raw: &str, max_chars: usize) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(max_chars + 16));
    let mut last_space = false;
    let mut chars_written = 0usize;
    let mut truncated = false;
    let bytes = raw;

    let mut i = 0;
    while i < bytes.len() {
        let rest = &bytes[i..];
        // Collapse inline data URLs cleanly instead of dumping base64 blobs.
        if rest.starts_with("data:")
            && let Some(semi) = rest.find(";base64,")
            && semi < 48
        {
            let b64_start = semi + ";base64,".len();
            let b64_len = rest[b64_start..]
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '+' && c != '/' && c != '=')
                .unwrap_or(rest.len() - b64_start);
            if b64_len >= 16 {
                let mime = &rest[5..semi];
                let tag = format!("[{mime} base64 {b64_len}ch]");
                for ch in tag.chars() {
                    if chars_written >= max_chars {
                        truncated = true;
                        break;
                    }
                    cleaned.push(ch);
                    chars_written += 1;
                }
                i += b64_start + b64_len;
                last_space = false;
                continue;
            }
        }
        // Mask obvious API key prefixes.
        let secret_prefix = ["sk-", "nvapi-", "AIza"]
            .into_iter()
            .find(|p| rest.starts_with(p));
        if let Some(pfx) = secret_prefix
            && rest.len() > pfx.len() + 8
        {
            let tok_len = rest
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ')'))
                .unwrap_or(rest.len());
            let tag = format!("{pfx}***");
            for ch in tag.chars() {
                if chars_written >= max_chars {
                    truncated = true;
                    break;
                }
                cleaned.push(ch);
                chars_written += 1;
            }
            i += tok_len;
            last_space = false;
            continue;
        }

        let Some(ch) = rest.chars().next() else {
            break;
        };
        i += ch.len_utf8();
        if ch.is_control() || ch.is_whitespace() {
            if !cleaned.is_empty() && !last_space {
                if chars_written >= max_chars {
                    truncated = true;
                    break;
                }
                cleaned.push(' ');
                chars_written += 1;
                last_space = true;
            }
        } else {
            if chars_written >= max_chars {
                truncated = true;
                break;
            }
            cleaned.push(ch);
            chars_written += 1;
            last_space = false;
        }
    }
    while cleaned.ends_with(' ') {
        cleaned.pop();
    }
    if truncated {
        cleaned.push_str("...");
    }
    cleaned
}

struct AiecoTracingLayer {
    logger: Arc<AiecoLogger>,
}

struct TracingFieldVisitor {
    message: Option<String>,
    extras: String,
}

impl TracingFieldVisitor {
    fn new() -> Self {
        Self {
            message: None,
            extras: String::new(),
        }
    }

    fn finish(self) -> String {
        match (self.message, self.extras.is_empty()) {
            (Some(msg), true) => msg,
            (Some(msg), false) => format!("{msg} ({})", self.extras),
            (None, true) => String::new(),
            (None, false) => self.extras,
        }
    }
}

impl Visit for TracingFieldVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.message = Some(format!("{value:?}"));
        } else {
            if !self.extras.is_empty() {
                self.extras.push_str(", ");
            }
            let _ = write!(&mut self.extras, "{}={value:?}", field.name());
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
        } else {
            if !self.extras.is_empty() {
                self.extras.push_str(", ");
            }
            let _ = write!(&mut self.extras, "{}={value}", field.name());
        }
    }
}

fn level_from_tracing(level: &Level) -> LogLevel {
    match *level {
        Level::ERROR => LogLevel::Error,
        Level::WARN => LogLevel::Warn,
        Level::INFO => LogLevel::Info,
        Level::DEBUG => LogLevel::Debug,
        Level::TRACE => LogLevel::Trace,
    }
}

impl<S: Subscriber> Layer<S> for AiecoTracingLayer {
    fn enabled(&self, metadata: &Metadata<'_>, _ctx: LayerContext<'_, S>) -> bool {
        let gate = self.logger.level_num();
        if gate == 0 {
            return false;
        }
        let lvl = level_from_tracing(metadata.level()).level_num();
        if !metadata.target().starts_with("aiecosystem") && lvl > LogLevel::Warn.level_num() && gate < LogLevel::Trace.level_num() {
            return false;
        }
        lvl <= gate
    }

    fn on_event(&self, event: &Event<'_>, _ctx: LayerContext<'_, S>) {
        let level = level_from_tracing(event.metadata().level());
        if !self.logger.is_level_enabled(level) {
            return;
        }
        let mut visitor = TracingFieldVisitor::new();
        event.record(&mut visitor);
        let target = event
            .metadata()
            .target()
            .strip_prefix("aiecosystem::")
            .unwrap_or(event.metadata().target())
            .split("::")
            .next()
            .unwrap_or("engine");
        self.logger.write_line(level, target, &visitor.finish());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_log_system_does_not_create_files_or_emit_lines() {
        let dir = std::env::temp_dir().join(format!("aieco_log_off_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let cfg = LogConfig {
            enabled: false,
            level: LogLevel::Trace,
            dir: dir.clone(),
            console: false,
            ..Default::default()
        };
        let proc_logger = init_process_logging(&cfg, false).unwrap();
        assert!(proc_logger.is_none());
        assert!(!dir.exists());

        let mut flow = FlowTrace::start(proc_logger, "API", "primary", "test");
        assert!(!flow.is_active());
        flow.pass("primary", "flux", "prompt=hello");
        flow.finish("ok");
        assert!(!dir.exists());
    }

    #[test]
    fn five_log_levels_filter_and_format_readable_route_chains() {
        let dir = std::env::temp_dir().join(format!("aieco_log_on_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let cfg = LogConfig {
            enabled: true,
            level: LogLevel::Info, // level 3 of 5
            dir: dir.clone(),
            console: false,
            ..Default::default()
        };
        let logger = AiecoLogger::open(cfg.clone(), false, false).unwrap();

        let mut flow = FlowTrace::start(Some(Arc::clone(&logger)), "API /v1/chat", "primary", "stream=false");
        flow.stage(LogLevel::Debug, "placement", "hidden below debug level");
        flow.stage(LogLevel::Trace, "prompt", "hidden below trace level");
        flow.pass("primary", "thinking_8b", "prompt=\"Design neon cityscape\"");
        flow.return_to("thinking_8b", "primary", "210 chars stored as $prev");
        flow.pass("primary", "qwen_image_edit", "prompt=$prev");
        flow.finish("hops=2");

        let lines = read_recent_logs(&cfg, 50).unwrap();
        assert_eq!(lines.len(), 5);
        assert!(lines[0].contains("[INFO ] flow"));
        assert!(lines[0].contains("REQ#0001 request -> primary"));
        assert!(lines[1].contains("primary -> thinking_8b (pass:"));
        assert!(lines[2].contains("thinking_8b -> primary (return:"));
        assert!(lines[3].contains("primary -> qwen_image_edit (pass:"));
        assert!(lines[4].contains("DONE request -> primary -> thinking_8b -> primary -> qwen_image_edit -> response"));
        assert!(!lines.iter().any(|l| l.contains("hidden below")));

        // Upgrade live to Level 5 (TRACE) and verify all 5 levels unlock without restart.
        let mut trace_cfg = cfg.clone();
        trace_cfg.level = LogLevel::Trace;
        logger.update_config(trace_cfg).unwrap();
        flow.stage(LogLevel::Debug, "placement", "visible at level 4");
        flow.stage(LogLevel::Trace, "prompt", "visible at level 5 (secret sk-abcdef1234567890)");
        let after = read_recent_logs(&cfg, 50).unwrap();
        assert_eq!(after.len(), 7);
        assert!(after[5].contains("[DEBUG] placement"));
        assert!(after[6].contains("[TRACE] prompt"));
        assert!(after[6].contains("sk-***"));
        assert!(!after[6].contains("sk-abcdef1234567890"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sanitize_single_line_masks_base64_and_collapses_newlines() {
        let msg = "line1\nimage=data:image/png;base64,ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\nline2";
        let sanitized = sanitize_single_line(msg, 200);
        assert!(!sanitized.contains('\n'));
        assert!(sanitized.contains("[image/png base64 36ch]"));
        assert!(!sanitized.contains("ABCDEFGHIJKLMNOPQRSTUVWXYZ"));
    }
}
