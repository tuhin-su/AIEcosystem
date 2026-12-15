use serde::de::Error as DeError;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::path::PathBuf;

/// Five severity levels supported by the AIEcosystem runtime log system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
#[repr(u8)]
pub enum LogLevel {
    Error = 1,
    Warn = 2,
    #[default]
    Info = 3,
    Debug = 4,
    Trace = 5,
}

impl LogLevel {
    pub const ALL: [LogLevel; 5] = [
        LogLevel::Error,
        LogLevel::Warn,
        LogLevel::Info,
        LogLevel::Debug,
        LogLevel::Trace,
    ];

    pub fn from_u8(num: u8) -> Option<Self> {
        match num {
            1 => Some(Self::Error),
            2 => Some(Self::Warn),
            3 => Some(Self::Info),
            4 => Some(Self::Debug),
            5 => Some(Self::Trace),
            _ => None,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "l1" | "err" | "error" => Some(Self::Error),
            "2" | "l2" | "warn" | "warning" => Some(Self::Warn),
            "3" | "l3" | "info" => Some(Self::Info),
            "4" | "l4" | "debug" => Some(Self::Debug),
            "5" | "l5" | "trace" => Some(Self::Trace),
            _ => None,
        }
    }

    pub const fn level_num(self) -> u8 {
        self as u8
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warn => "warn",
            Self::Info => "info",
            Self::Debug => "debug",
            Self::Trace => "trace",
        }
    }

    pub const fn badge(self) -> &'static str {
        match self {
            Self::Error => "ERROR",
            Self::Warn => "WARN ",
            Self::Info => "INFO ",
            Self::Debug => "DEBUG",
            Self::Trace => "TRACE",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::Error => "Fatal runtime errors & failed requests",
            Self::Warn => "Fallbacks, retries & recoverable warnings",
            Self::Info => "Request -> model -> model flow & lifecycle",
            Self::Debug => "Placement decisions, token counts & Soul/delegation state",
            Self::Trace => "Full step trace & sanitized prompt/arg previews",
        }
    }
}

impl fmt::Display for LogLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for LogLevel {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for LogLevel {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        match value {
            serde_json::Value::String(s) => Self::parse(&s).ok_or_else(|| {
                D::Error::custom(format!(
                    "Invalid log.level '{s}'; expected 1..=5 or error|warn|info|debug|trace"
                ))
            }),
            serde_json::Value::Number(n) => n
                .as_u64()
                .and_then(|v| u8::try_from(v).ok())
                .and_then(Self::from_u8)
                .ok_or_else(|| {
                    D::Error::custom("Invalid numeric log.level; expected 1..=5")
                }),
            other => Err(D::Error::custom(format!(
                "Invalid log.level type ({other}); expected string or integer 1..=5"
            ))),
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_file_name() -> String {
    "aieco.log".to_string()
}

fn default_max_size_mib() -> u64 {
    32
}

fn default_max_files() -> usize {
    5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LogConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub level: LogLevel,
    pub dir: PathBuf,
    #[serde(default = "default_file_name")]
    pub file_name: String,
    #[serde(default = "default_true")]
    pub console: bool,
    #[serde(default = "default_max_size_mib")]
    pub max_size_mib: u64,
    #[serde(default = "default_max_files")]
    pub max_files: usize,
}

impl LogConfig {
    /// Returns the resolved primary log file path (`<dir>/<file_name>`).
    pub fn log_file_path(&self) -> PathBuf {
        let name = self.file_name.trim();
        let file = if name.is_empty() { "aieco.log" } else { name };
        self.dir.join(file)
    }
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            level: LogLevel::Info,
            dir: PathBuf::from("data/logs"),
            file_name: default_file_name(),
            console: true,
            max_size_mib: default_max_size_mib(),
            max_files: default_max_files(),
        }
    }
}
