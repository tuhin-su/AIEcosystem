mod enums;
mod models;
mod telemetry;

pub use enums::{AllocationMode, GpuVendor};
pub use models::{GpuDevice, ModelFitAssessment};
pub use telemetry::{GamingStatus, LiveGpuTelemetry};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::process::Command;
use sysinfo::System;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub probed_at: String,
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_threads: usize,
    pub optimal_threads: usize,
    pub ram_total_mib: u64,
    pub ram_available_mib: u64,
    pub memlock_limit_kib: Option<u64>,
    pub load_mode: String,
    pub gpus: Vec<GpuDevice>,
    pub total_vram_mib: u64,
    pub allocation_mode: AllocationMode,
    pub max_concurrent_gpu_models: usize,
    pub tensor_split: Option<String>,
    pub prefer_kv_in_ram_above_ctx: u32,
}

impl HardwareProfile {
    pub fn load_or_probe(path: &Path, force_update: bool) -> Result<Self> {
        if !force_update && path.exists() {
            let raw = fs::read_to_string(path)?;
            if let Ok(profile) = toml::from_str::<HardwareProfile>(&raw) {
                return Ok(profile);
            }
        }
        let profile = Self::probe_system();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, toml::to_string_pretty(&profile)?)?;
        Ok(profile)
    }

    pub fn probe_system() -> Self {
        let mut sys = System::new_all();
        sys.refresh_all();

        let physical_cores = sys.physical_core_count().unwrap_or(4).max(1);
        let logical_threads = sys.cpus().len().max(1);
        let cpu_brand = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Unknown CPU".to_string());

        let ram_total_mib = sys.total_memory() / (1024 * 1024);
        let ram_available_mib = sys.available_memory() / (1024 * 1024);
        let optimal_threads = physical_cores.clamp(1, 16);

        let memlock_limit_kib = detect_memlock_kib();
        let load_mode = match memlock_limit_kib {
            Some(kib) if kib > 8 * 1024 * 1024 => "mmap+mlock".to_string(),
            _ => "none".to_string(),
        };

        let mut gpus = detect_nvidia_gpus();
        if gpus.is_empty() {
            gpus = detect_amd_or_drm_gpus();
        }
        if gpus.is_empty() && std::env::consts::OS == "macos" && std::env::consts::ARCH == "aarch64"
        {
            let unified_vram = (ram_total_mib * 3) / 4;
            gpus.push(GpuDevice {
                index: 0,
                name: "Apple Silicon Unified GPU".to_string(),
                vendor: GpuVendor::AppleMetal,
                vram_total_mib: unified_vram,
                vram_free_mib: (ram_available_mib * 3) / 4,
            });
        }

        let total_vram_mib: u64 = gpus.iter().map(|g| g.vram_total_mib).sum();

        let (allocation_mode, max_concurrent_gpu_models, tensor_split, prefer_kv_in_ram_above_ctx) =
            plan_allocation(&gpus, total_vram_mib);

        Self {
            probed_at: chrono::Utc::now().to_rfc3339(),
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu_brand,
            physical_cores,
            logical_threads,
            optimal_threads,
            ram_total_mib,
            ram_available_mib,
            memlock_limit_kib,
            load_mode,
            gpus,
            total_vram_mib,
            allocation_mode,
            max_concurrent_gpu_models,
            tensor_split,
            prefer_kv_in_ram_above_ctx,
        }
    }

    /// Evaluates whether a given model fits comfortably on this machine without guessing.
    /// Explicitly warns if a model is too heavy (or suggests single-model / hybrid mode).
    pub fn assess_model_fit(
        &self,
        model_name: &str,
        model_size_mib: f64,
        mmproj_size_mib: f64,
        single_model_mode: bool,
    ) -> ModelFitAssessment {
        self.assess_model_fit_with_vram(
            model_name,
            model_size_mib,
            mmproj_size_mib,
            single_model_mode,
            None,
            false,
        )
    }

    /// Evaluates model fit against either total hardware VRAM (`live_free_vram_mib = None`)
    /// or live remaining free VRAM during Gaming Mode, automatically offloading layers or
    /// everything to system RAM when needed instead of blocking requests.
    pub fn assess_model_fit_with_vram(
        &self,
        model_name: &str,
        model_size_mib: f64,
        mmproj_size_mib: f64,
        single_model_mode: bool,
        live_free_vram_mib: Option<u64>,
        prefer_cpu_offload: bool,
    ) -> ModelFitAssessment {
        let total_weights_mib = model_size_mib + mmproj_size_mib;
        let usable_ram_mib = self.ram_available_mib.max(self.ram_total_mib / 2) as f64;
        let force_cpu_only = prefer_cpu_offload
            || self.gpus.is_empty()
            || self.total_vram_mib == 0
            || live_free_vram_mib.is_some_and(|free| free < 1400);

        if force_cpu_only {
            if total_weights_mib + 1500.0 > usable_ram_mib {
                return ModelFitAssessment {
                    runnable: false,
                    warning: Some(format!(
                        "Model '{model_name}' (~{total_weights_mib:.0} MiB) is too heavy for available RAM (~{usable_ram_mib:.0} MiB) on CPU offload. Run a smaller single model."
                    )),
                    recommended_ngl: 0,
                    use_nkvo: true,
                    recommended_ctx: 4096,
                    cpu_only: true,
                    tensor_split: None,
                };
            }
            let reason_note = if self.gpus.is_empty() || self.total_vram_mib == 0 {
                "on CPU-only hardware".to_string()
            } else {
                format!(
                    "during Gaming Mode (free VRAM={} MiB; 0 MiB VRAM used)",
                    live_free_vram_mib.unwrap_or(0)
                )
            };
            let headroom_mib = usable_ram_mib - total_weights_mib;
            let cpu_ctx = if headroom_mib >= 12000.0 {
                65536
            } else if headroom_mib >= 6000.0 {
                32768
            } else {
                8192
            };
            return ModelFitAssessment {
                runnable: true,
                warning: (total_weights_mib > 5000.0 || !self.gpus.is_empty()).then(|| {
                    format!(
                        "Model '{model_name}' offloaded completely to system RAM (~{total_weights_mib:.0} MiB) {reason_note}."
                    )
                }),
                recommended_ngl: 0,
                use_nkvo: true,
                recommended_ctx: cpu_ctx,
                cpu_only: true,
                tensor_split: None,
            };
        }

        let effective_vram = match live_free_vram_mib {
            Some(free) => free.saturating_sub(650) as f64,
            None => self
                .gpus
                .iter()
                .map(|g| g.vram_total_mib.saturating_sub(650))
                .sum::<u64>() as f64,
        };

        if total_weights_mib + 1100.0 <= effective_vram {
            // Fits completely in VRAM with room for Q8_0 KV cache
            return ModelFitAssessment {
                runnable: true,
                warning: None,
                recommended_ngl: -1,
                use_nkvo: false,
                recommended_ctx: 16384,
                cpu_only: false,
                tensor_split: self.tensor_split.clone(),
            };
        }

        // Needs hybrid GPU + RAM offload (or exceeds total memory)
        if total_weights_mib + 2800.0 > effective_vram + usable_ram_mib {
            return ModelFitAssessment {
                runnable: false,
                warning: Some(format!(
                    "Model '{model_name}' (~{total_weights_mib:.0} MiB) is too heavy for this PC's VRAM ({:.0} MiB) + available RAM ({usable_ram_mib:.0} MiB). Use single-model mode with a smaller primary model.",
                    self.total_vram_mib
                )),
                recommended_ngl: 0,
                use_nkvo: true,
                recommended_ctx: 4096,
                cpu_only: false,
                tensor_split: None,
            };
        }

        // Estimate proportional GPU layers assuming ~36-40 layers baseline
        let gpu_ratio = ((effective_vram - 500.0).max(0.0) / model_size_mib).clamp(0.0, 0.9);
        let approx_ngl = (gpu_ratio * 36.0).round() as i32;
        if approx_ngl < 4 && live_free_vram_mib.is_some() {
            return self.assess_model_fit_with_vram(
                model_name,
                model_size_mib,
                mmproj_size_mib,
                single_model_mode,
                live_free_vram_mib,
                true,
            );
        }
        let mode_hint = if live_free_vram_mib.is_some() {
            " (gaming VRAM headroom preserved)"
        } else if single_model_mode {
            " (single-model mode active)"
        } else {
            " (consider single-model mode or hybrid swap)"
        };

        ModelFitAssessment {
            runnable: true,
            warning: Some(format!(
                "Model '{model_name}' (~{total_weights_mib:.0} MiB) exceeds available VRAM ({effective_vram:.0} MiB); offloading KV cache to RAM (-nkvo) and pinning ~{} GPU layers{mode_hint}.",
                approx_ngl.max(1)
            )),
            recommended_ngl: approx_ngl.max(1),
            use_nkvo: true,
            recommended_ctx: 16384,
            cpu_only: false,
            tensor_split: self.tensor_split.clone(),
        }
    }

    pub fn build_llama_args(
        &self,
        model_path: &str,
        mmproj_path: Option<&str>,
        ctx: u32,
        ngl: i32,
        use_nkvo: bool,
        cpu_only: bool,
        kv_cache_type: Option<&str>,
        lora_dir: Option<&str>,
        loras: Option<&[String]>,
    ) -> Vec<String> {
        let batch_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(self.optimal_threads)
            .max(self.optimal_threads);
        let mut args = vec![
            "-m".to_string(),
            model_path.to_string(),
            "-fit".to_string(),
            "off".to_string(),
            "-c".to_string(),
            ctx.to_string(),
            "-np".to_string(),
            "1".to_string(),
            "-t".to_string(),
            self.optimal_threads.to_string(),
            "-tb".to_string(),
            batch_threads.to_string(),
            "--poll".to_string(),
            "0".to_string(),
            "-lm".to_string(),
            self.load_mode.clone(),
            "-cb".to_string(),
            "--no-warmup".to_string(),
        ];

        if let Some(mm) = mmproj_path {
            args.push("--mmproj".to_string());
            args.push(mm.to_string());
        }

        if cpu_only || self.gpus.is_empty() {
            args.extend([
                "-dev".to_string(),
                "none".to_string(),
                "-ngl".to_string(),
                "0".to_string(),
            ]);
        } else {
            let kv_type = kv_cache_type
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("q8_0");
            args.extend([
                "-ngl".to_string(),
                ngl.to_string(),
                "-fa".to_string(),
                "on".to_string(),
                "-ctk".to_string(),
                kv_type.to_string(),
                "-ctv".to_string(),
                kv_type.to_string(),
            ]);
            if use_nkvo {
                args.push("-nkvo".to_string());
            }
            if let Some(split) = &self.tensor_split {
                args.push("-ts".to_string());
                args.push(split.clone());
            }
        }

        // LoRA support for llama.cpp
        if let Some(dir) = lora_dir.map(str::trim).filter(|s| !s.is_empty()) {
            let wants_lora = loras.as_deref().is_some_and(|l| !l.is_empty());
            if wants_lora {
                args.push("--lora-dir".to_string());
                args.push(dir.to_string());
            }
            if let Some(loras) = loras {
                for lora in loras {
                    let trimmed = lora.trim();
                    if !trimmed.is_empty() {
                        // Parse "name:weight" or just "name"
                        if let Some((name, weight_str)) = trimmed.rsplit_once(':')
                            && let Ok(weight) = weight_str.trim().parse::<f32>()
                            && weight.is_finite()
                        {
                            args.push("--lora-scaled".to_string());
                            args.push(name.trim().to_string());
                            args.push(weight.to_string());
                        } else {
                            args.push("--lora".to_string());
                            args.push(trimmed.to_string());
                        }
                    }
                }
            }
        }

        args
    }
}

fn plan_allocation(
    gpus: &[GpuDevice],
    total_vram_mib: u64,
) -> (AllocationMode, usize, Option<String>, u32) {
    if gpus.is_empty() || total_vram_mib == 0 {
        return (AllocationMode::CpuOnly, 0, None, 0);
    }
    if gpus.len() >= 2 {
        let split = gpus
            .iter()
            .map(|g| g.vram_total_mib.max(1).to_string())
            .collect::<Vec<_>>()
            .join(",");
        let concurrent = if total_vram_mib >= 16384 {
            gpus.len()
        } else {
            1
        };
        return (
            AllocationMode::MultiGpuBalanced,
            concurrent,
            Some(split),
            32768,
        );
    }
    if total_vram_mib >= 14000 {
        (AllocationMode::SingleGpuMultiResident, 2, None, 32768)
    } else {
        (AllocationMode::SingleGpuExclusiveSlot, 1, None, 16384)
    }
}

pub fn current_free_vram_mib() -> Option<u64> {
    let gpus = detect_nvidia_gpus();
    if gpus.is_empty() {
        return None;
    }
    Some(gpus.iter().map(|g| g.vram_free_mib).sum())
}

pub fn query_live_gpu_telemetry() -> Vec<LiveGpuTelemetry> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Option<(std::time::Instant, Vec<LiveGpuTelemetry>)>>> =
        std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(None));
    if let Ok(guard) = cache.lock()
        && let Some((ts, cached)) = guard.as_ref()
        && ts.elapsed() < std::time::Duration::from_millis(500)
    {
        return cached.clone();
    }
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let result: Vec<LiveGpuTelemetry> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let p: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if p.len() < 4 {
                return None;
            }
            Some(LiveGpuTelemetry {
                index: p[0].parse().ok()?,
                name: p[1].to_string(),
                vram_used_mib: p[2].parse().ok()?,
                vram_total_mib: p[3].parse().ok()?,
                gpu_util_pct: p.get(4).and_then(|v| v.parse::<f32>().ok()).map(|u| u.round() as u32),
                temp_c: p.get(5).and_then(|v| v.parse::<f32>().ok()).map(|t| t.round() as u32),
            })
        })
        .collect();
    if let Ok(mut guard) = cache.lock() {
        *guard = Some((std::time::Instant::now(), result.clone()));
    }
    result
}

pub fn query_gpu_compute_vram_by_pid() -> std::collections::HashMap<u32, u64> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Option<(std::time::Instant, std::collections::HashMap<u32, u64>)>>> =
        std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(None));
    if let Ok(guard) = cache.lock()
        && let Some((ts, cached)) = guard.as_ref()
        && ts.elapsed() < std::time::Duration::from_millis(500)
    {
        return cached.clone();
    }
    let mut map = std::collections::HashMap::new();
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return map;
    };
    if !out.status.success() {
        return map;
    }
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let p: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if p.len() >= 2
            && let (Ok(pid), Ok(mib)) = (p[0].parse::<u32>(), p[1].parse::<u64>())
        {
            *map.entry(pid).or_insert(0) += mib;
        }
    }
    if let Ok(mut guard) = cache.lock() {
        *guard = Some((std::time::Instant::now(), map.clone()));
    }
    map
}

fn detect_nvidia_gpus() -> Vec<GpuDevice> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output();

    let Ok(out) = out else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }

    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if parts.len() < 4 {
                return None;
            }
            Some(GpuDevice {
                index: parts[0].parse().ok()?,
                name: parts[1].to_string(),
                vendor: GpuVendor::NvidiaCuda,
                vram_total_mib: parts[2].parse().ok()?,
                vram_free_mib: parts[3].parse().ok()?,
            })
        })
        .collect()
}

fn detect_amd_or_drm_gpus() -> Vec<GpuDevice> {
    let mut gpus = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return gpus;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev_dir = entry.path().join("device");
        let vram_path = dev_dir.join("mem_info_vram_total");
        if let Ok(raw) = fs::read_to_string(&vram_path)
            && let Ok(bytes) = raw.trim().parse::<u64>()
        {
            let total_mib = bytes / (1024 * 1024);
            if total_mib > 0 {
                gpus.push(GpuDevice {
                    index: gpus.len(),
                    name: format!("DRM GPU ({name})"),
                    vendor: GpuVendor::AmdRocm,
                    vram_total_mib: total_mib,
                    vram_free_mib: total_mib,
                });
            }
        }
    }
    gpus
}

fn detect_memlock_kib() -> Option<u64> {
    #[cfg(unix)]
    {
        let out = Command::new("sh").args(["-c", "ulimit -l"]).output().ok()?;
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s == "unlimited" {
            return Some(u64::MAX);
        }
        s.parse::<u64>().ok()
    }
    #[cfg(not(unix))]
    {
        None
    }
}

pub(crate) fn is_aieco_runtime_process(pid: u32, proc_name: &str) -> bool {
    const RUNTIME_BINS: [&str; 5] = ["llama-server", "llama-cli", "sd-server", "sd-cli", "aieco"];
    let norm = Path::new(proc_name.trim())
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(proc_name)
        .to_lowercase();
    if RUNTIME_BINS.iter().any(|b| norm == *b) {
        return true;
    }
    if let Ok(exe) = fs::read_link(format!("/proc/{pid}/exe")) {
        let exe_str = exe.to_string_lossy().to_lowercase();
        if exe_str.contains("/runtimes/") {
            return true;
        }
        if let Some(fname) = exe.file_name().and_then(|s| s.to_str()) {
            let fl = fname.to_lowercase();
            if RUNTIME_BINS.iter().any(|b| fl == *b) {
                return true;
            }
        }
    }
    false
}

pub fn scan_proc_comms() -> Vec<(u32, String)> {
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let pid_str = entry.file_name();
            let Some(pid_num) = pid_str.to_str().and_then(|s| s.parse::<u32>().ok()) else {
                continue;
            };
            if let Ok(comm) = fs::read_to_string(entry.path().join("comm")) {
                out.push((pid_num, comm.trim().to_string()));
            }
        }
    }
    out
}

fn fast_process_hint_match(own_pids: &HashSet<u32>, process_hints: &[String]) -> Option<String> {
    if process_hints.is_empty() {
        return None;
    }
    let lowered_hints: Vec<String> = process_hints.iter().map(|h| h.to_lowercase()).collect();
    if let Ok(entries) = fs::read_dir("/proc") {
        let mut saw_any = false;
        for entry in entries.flatten() {
            let pid_str = entry.file_name();
            let Some(pid_num) = pid_str.to_str().and_then(|s| s.parse::<u32>().ok()) else {
                continue;
            };
            saw_any = true;
            if own_pids.contains(&pid_num) {
                continue;
            }
            if let Ok(comm) = fs::read_to_string(entry.path().join("comm")) {
                let pname = comm.trim().to_lowercase();
                if lowered_hints
                    .iter()
                    .any(|hl| pname == *hl || pname.starts_with(hl.as_str()))
                {
                    return Some(format!("Detected gaming process '{pname}'"));
                }
            }
        }
        if saw_any {
            return None;
        }
    }
    let mut sys = System::new();
    sys.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::All,
        true,
        sysinfo::ProcessRefreshKind::new(),
    );
    for (pid, proc_info) in sys.processes() {
        if own_pids.contains(&pid.as_u32()) {
            continue;
        }
        let pname = proc_info.name().to_string_lossy().to_lowercase();
        if lowered_hints
            .iter()
            .any(|hl| pname == *hl || pname.starts_with(hl.as_str()))
        {
            return Some(format!("Detected gaming process '{pname}'"));
        }
    }
    None
}

pub fn check_gaming_and_power_with_vram(
    own_pids: &HashSet<u32>,
    vram_trigger_mib: u64,
    process_hints: &[String],
    need_free_vram: bool,
) -> GamingStatus {
    let mut external_vram_mib = 0u64;
    let mut reason = None;

    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        && out.status.success()
    {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if parts.len() >= 3
                && let (Ok(pid), Ok(mib)) = (parts[0].parse::<u32>(), parts[2].parse::<u64>())
                && !own_pids.contains(&pid)
                && !is_aieco_runtime_process(pid, parts[1])
            {
                external_vram_mib = external_vram_mib.saturating_add(mib);
                if mib >= vram_trigger_mib && reason.is_none() {
                    reason = Some(format!("External GPU process {} ({mib} MiB)", parts[1]));
                }
            }
        }
    }

    if reason.is_none() {
        reason = fast_process_hint_match(own_pids, process_hints);
    }

    let free_vram_mib = if need_free_vram {
        detect_nvidia_gpus()
            .iter()
            .map(|g| g.vram_free_mib)
            .sum::<u64>()
    } else {
        0
    };

    let on_ac_power = is_on_ac_power();

    GamingStatus {
        active: reason.is_some() || external_vram_mib >= vram_trigger_mib,
        reason,
        external_vram_mib,
        free_vram_mib,
        on_ac_power,
    }
}

fn is_on_ac_power() -> bool {
    let Ok(entries) = fs::read_dir("/sys/class/power_supply") else {
        return true;
    };
    let mut saw_any = false;
    for e in entries.flatten() {
        let online = e.path().join("online");
        if let Ok(val) = fs::read_to_string(online) {
            saw_any = true;
            if val.trim() == "1" {
                return true;
            }
        }
    }
    !saw_any
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_llama_args_disables_busy_polling() {
        let hw = HardwareProfile {
            probed_at: "2026-01-01T00:00:00Z".to_string(),
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            cpu_brand: "Test CPU".to_string(),
            physical_cores: 4,
            logical_threads: 8,
            optimal_threads: 4,
            ram_total_mib: 32768,
            ram_available_mib: 24576,
            memlock_limit_kib: None,
            load_mode: "none".to_string(),
            gpus: vec![],
            total_vram_mib: 0,
            allocation_mode: AllocationMode::CpuOnly,
            max_concurrent_gpu_models: 1,
            tensor_split: None,
            prefer_kv_in_ram_above_ctx: 16384,
        };
        let args = hw.build_llama_args("model.gguf", None, 16384, 0, true, true, None, None, None);
        let poll_pos = args.iter().position(|a| a == "--poll").expect("missing --poll");
        assert_eq!(args.get(poll_pos + 1).map(String::as_str), Some("0"));
    }
}
