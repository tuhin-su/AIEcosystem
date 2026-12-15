use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct LiveProcessEntry {
    pub pid: u32,
    pub name: String,
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    pub rss_mib: u64,
    pub vram_mib: u64,
    pub cpu_pct: f32,
}
