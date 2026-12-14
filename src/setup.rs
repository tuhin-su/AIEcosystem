//! Native install and model-runtime preparation commands.
//!
//! This module keeps project setup logic in Rust. `git`, `cmake`, `tar`, and
//! the C++ compiler are invoked as native build tools for the upstream C++
//! runtimes; no shell or Python setup scripts are required.

use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};

const OCR_SOURCE_REVISION: &str = "3c809f44383bcebc318b8cddd8c6d11aaa861e9b";
const OCR_PATCH_REVISION: &str = "5fefa3ac967437833632881dcc35b94954107427";
const ONNX_RUNTIME_VERSION: &str = "1.32.0";
const ONNX_RUNTIME_SHA256: &str =
    "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503";

pub fn prepare_install(source: &Path, install_home: &Path) -> Result<()> {
    let source = absolute_path(source)?;
    let install_home = absolute_path(install_home)?;
    let config_path = install_home.join("config/config.json");
    let parent = config_path
        .parent()
        .context("Install config has no parent directory")?;
    fs::create_dir_all(parent)?;

    let previous: Value = fs::read(&config_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_else(|| json!({}));
    let old_values = previous
        .get("mcp")
        .and_then(Value::as_object)
        .or_else(|| previous.get("communicator").and_then(Value::as_object));
    let bind = old_values
        .and_then(|values| values.get("http_bind"))
        .and_then(Value::as_str)
        .unwrap_or("127.0.0.1:7878");
    let config = json!({
        "mcp": {
            "enabled": true,
            "http_bind": bind,
            "token_file": source.join("data/mcp-token"),
        },
        "data_dir": source.join("data"),
        "manifest_path": install_home.join("models/manifest.toml"),
        "hardware_profile_path": source.join("config/hardware_profile.toml"),
        "single_model_mode": previous.get("single_model_mode").and_then(Value::as_bool).unwrap_or(false),
    });
    let bytes = serde_json::to_vec_pretty(&config)?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let temporary = parent.join(format!("config.json.{}.{}", std::process::id(), nonce));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| -> Result<()> {
        file.write_all(&bytes)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&temporary, fs::Permissions::from_mode(0o600))?;
        }
        fs::rename(&temporary, &config_path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

pub fn write_service_unit(install_home: &Path, unit_path: &Path) -> Result<()> {
    let install_home = absolute_path(install_home)?;
    let unit_path = absolute_path(unit_path)?;
    let binary = install_home.join("target/release/aieco");
    if !binary.is_file() {
        bail!("Installed brain binary is missing: {}", binary.display());
    }
    let quote = |path: &Path| {
        let value = path
            .to_string_lossy()
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('%', "%%");
        format!("\"{value}\"")
    };
    let contents = format!(
        "[Unit]\nDescription=AIEcosystem local model brain MCP service\nAfter=default.target\n\n[Service]\nType=simple\nWorkingDirectory={}\nEnvironment=AIECO_HOME={}\nExecStart={} --home {} --config {}/config/config.json serve\nRestart=on-failure\nRestartSec=5\nNoNewPrivileges=true\nRestrictSUIDSGID=true\nProtectSystem=full\nUMask=0077\nKillMode=mixed\nTimeoutStopSec=15\n\n[Install]\nWantedBy=default.target\n",
        quote(&install_home),
        quote(&install_home),
        quote(&binary),
        quote(&install_home),
        quote(&install_home)
    );
    let parent = unit_path
        .parent()
        .context("User service unit has no parent directory")?;
    fs::create_dir_all(parent)?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let temporary = parent.join(format!(
        "aiecosystem.service.{}.{}",
        std::process::id(),
        nonce
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| -> Result<()> {
        file.write_all(contents.as_bytes())?;
        file.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&temporary, fs::Permissions::from_mode(0o600))?;
        }
        fs::rename(&temporary, unit_path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

pub async fn build_ocr_runtime(output_dir: &Path, build_root: &Path) -> Result<()> {
    let output_dir = absolute_path(output_dir)?;
    let build_root = absolute_path(build_root)?;
    let source_dir = build_root.join("llama.cpp");
    let build_dir = source_dir.join("build");
    let patch_file = build_root.join("unlimited-ocr2.patch");
    let marker = output_dir.join(".aieco-ocr2-version");
    let expected = format!("{OCR_SOURCE_REVISION}:{OCR_PATCH_REVISION}");

    if output_dir.join("bin/llama-server").is_file()
        && fs::read_to_string(&marker).is_ok_and(|value| value.trim() == expected)
    {
        println!("Patched OCR runtime is already built ({expected}).");
        return Ok(());
    }
    for program in ["git", "cmake", "c++"] {
        if !program_exists(program) {
            bail!("Cannot build the OCR runtime: required native tool '{program}' was not found");
        }
    }
    fs::create_dir_all(&build_root)?;
    if !source_dir.join(".git").is_dir() {
        run(
            Command::new("git")
                .args([
                    "clone",
                    "--filter=blob:none",
                    "--no-checkout",
                    "https://github.com/ggml-org/llama.cpp.git",
                ])
                .arg(&source_dir),
            "cloning llama.cpp",
        )?;
    }
    if !run_status(Command::new("git").arg("-C").arg(&source_dir).args([
        "cat-file",
        "-e",
        &format!("{OCR_SOURCE_REVISION}^{{commit}}"),
    ]))? {
        run(
            Command::new("git").arg("-C").arg(&source_dir).args([
                "fetch",
                "--filter=blob:none",
                "origin",
                OCR_SOURCE_REVISION,
            ]),
            "fetching pinned llama.cpp revision",
        )?;
    }
    if !run_status(Command::new("git").arg("-C").arg(&source_dir).args([
        "cat-file",
        "-e",
        &format!("{OCR_SOURCE_REVISION}^{{commit}}"),
    ]))? {
        bail!(
            "Pinned llama.cpp commit {OCR_SOURCE_REVISION} is not available in {}",
            source_dir.display()
        );
    }
    run(
        Command::new("git").arg("-C").arg(&source_dir).args([
            "checkout",
            "--force",
            "--detach",
            OCR_SOURCE_REVISION,
        ]),
        "checking out pinned llama.cpp",
    )?;
    run(
        Command::new("git")
            .arg("-C")
            .arg(&source_dir)
            .args(["clean", "-fdx", "-e", "/build/"]),
        "cleaning llama.cpp source tree",
    )?;

    let patch_url = format!(
        "https://huggingface.co/cicaba/Unlimited-OCR-2-GGUF/resolve/{OCR_PATCH_REVISION}/llama.cpp-patch/unlimited-ocr2.patch"
    );
    let client = download_client()?;
    let patch = client
        .get(&patch_url)
        .send()
        .await?
        .error_for_status()?
        .bytes()
        .await?;
    fs::write(&patch_file, &patch)?;
    run(
        Command::new("git")
            .arg("-C")
            .arg(&source_dir)
            .arg("apply")
            .arg("--check")
            .arg(&patch_file),
        "checking OCR runtime patch",
    )?;
    run(
        Command::new("git")
            .arg("-C")
            .arg(&source_dir)
            .arg("apply")
            .arg(&patch_file),
        "applying OCR runtime patch",
    )?;

    let cuda = program_exists("nvcc");
    if !cuda {
        eprintln!("CUDA toolkit not found; building the OCR runtime for CPU.");
    }
    let cuda_flag = if cuda { "ON" } else { "OFF" };
    run(
        Command::new("cmake")
            .arg("-S")
            .arg(&source_dir)
            .arg("-B")
            .arg(&build_dir)
            .args([
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_INSTALL_RPATH=$ORIGIN/../lib",
                "-DLLAMA_BUILD_SERVER=ON",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_TOOLS=ON",
            ])
            .arg(format!("-DGGML_CUDA={cuda_flag}")),
        "configuring patched OCR runtime",
    )?;
    let jobs = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .to_string();
    run(
        Command::new("cmake")
            .arg("--build")
            .arg(&build_dir)
            .args(["--config", "Release", "--target", "llama-server", "-j"])
            .arg(jobs),
        "building patched OCR llama-server",
    )?;

    let server = build_dir.join("bin/llama-server");
    if !server.is_file() {
        bail!("OCR build completed without producing {}", server.display());
    }
    fs::create_dir_all(output_dir.join("bin"))?;
    fs::create_dir_all(output_dir.join("lib"))?;
    fs::copy(&server, output_dir.join("bin/llama-server"))?;
    copy_shared_libraries(&build_dir, &output_dir.join("lib"))?;
    fs::write(&marker, format!("{expected}\n"))?;
    println!(
        "Built patched OCR llama-server at {}.",
        output_dir.join("bin/llama-server").display()
    );
    Ok(())
}

pub async fn prepare_onnx_runtime(home: &Path) -> Result<()> {
    if !cfg!(target_os = "linux") || std::env::consts::ARCH != "x86_64" {
        bail!("The pinned bundled ONNX Runtime archive currently supports Linux x86_64 only");
    }
    let home = absolute_path(home)?;
    let runtime_dir = home.join("runtimes/onnxruntime");
    let library = runtime_dir.join("lib/libonnxruntime.so");
    let marker = runtime_dir.join(".aieco-onnxruntime-version");
    if library.is_file()
        && fs::read_to_string(&marker).is_ok_and(|value| value.trim() == ONNX_RUNTIME_VERSION)
    {
        println!("ONNX Runtime {ONNX_RUNTIME_VERSION} is already prepared.");
        return Ok(());
    }

    let build_root = home.join("target/onnx-runtime");
    fs::create_dir_all(&build_root)?;
    let archive = build_root.join(format!("onnxruntime-linux-x64-{ONNX_RUNTIME_VERSION}.tgz"));
    let url = format!(
        "https://github.com/microsoft/onnxruntime/releases/download/v{ONNX_RUNTIME_VERSION}/onnxruntime-linux-x64-{ONNX_RUNTIME_VERSION}.tgz"
    );
    if !archive.is_file() {
        let response = download_client()?
            .get(url)
            .send()
            .await?
            .error_for_status()?;
        let bytes = response
            .bytes()
            .await
            .context("Downloading ONNX Runtime archive")?;
        fs::write(&archive, bytes)?;
    }
    let archive_bytes = fs::read(&archive)?;
    let archive_hash = format!("{:x}", Sha256::digest(&archive_bytes));
    if archive_hash != ONNX_RUNTIME_SHA256 {
        let _ = fs::remove_file(&archive);
        bail!(
            "ONNX Runtime archive SHA-256 mismatch: expected {ONNX_RUNTIME_SHA256}, got {archive_hash}"
        );
    }
    let extracted = build_root.join(format!("onnxruntime-linux-x64-{ONNX_RUNTIME_VERSION}"));
    if extracted.exists() {
        fs::remove_dir_all(&extracted)?;
    }
    fs::create_dir_all(&extracted)?;
    run(
        Command::new("tar")
            .arg("-xzf")
            .arg(&archive)
            .arg("-C")
            .arg(&extracted),
        "extracting ONNX Runtime",
    )?;
    let source_lib = extracted.join(format!("onnxruntime-linux-x64-{ONNX_RUNTIME_VERSION}/lib"));
    if !source_lib.join("libonnxruntime.so").exists() {
        bail!("ONNX Runtime archive did not contain the expected libonnxruntime.so");
    }
    fs::create_dir_all(runtime_dir.join("lib"))?;
    copy_directory_contents(&source_lib, &runtime_dir.join("lib"))?;
    fs::write(marker, format!("{ONNX_RUNTIME_VERSION}\n"))?;
    println!(
        "Prepared native ONNX Runtime {ONNX_RUNTIME_VERSION} at {}.",
        runtime_dir.display()
    );
    Ok(())
}

fn absolute_path(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir()?.join(path))
    }
}

fn download_client() -> Result<Client> {
    Ok(Client::builder()
        .user_agent("AIEcosystem native runtime setup")
        .build()?)
}

fn program_exists(program: &str) -> bool {
    Command::new(program)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

fn run(command: &mut Command, description: &str) -> Result<()> {
    let status = command
        .status()
        .with_context(|| format!("Could not start {description}"))?;
    if !status.success() {
        bail!("Failed while {description} (exit status: {status})");
    }
    Ok(())
}

fn run_status(command: &mut Command) -> Result<bool> {
    Ok(command.status().context("Could not start git")?.success())
}

fn copy_shared_libraries(source: &Path, destination: &Path) -> Result<()> {
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            copy_shared_libraries(&path, destination)?;
        } else if entry.file_name().to_string_lossy().starts_with("lib")
            && entry.file_name().to_string_lossy().contains(".so")
        {
            let target = destination.join(entry.file_name());
            if file_type.is_symlink() {
                let link_target = fs::read_link(&path)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::symlink;
                    let _ = fs::remove_file(&target);
                    symlink(link_target, target)?;
                }
            } else {
                fs::copy(path, target)?;
            }
        }
    }
    Ok(())
}

fn copy_directory_contents(source: &Path, destination: &Path) -> Result<()> {
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let from = entry.path();
        let to = destination.join(entry.file_name());
        let ty = entry.file_type()?;
        if ty.is_dir() {
            fs::create_dir_all(&to)?;
            copy_directory_contents(&from, &to)?;
        } else if ty.is_symlink() {
            let target = fs::read_link(&from)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::symlink;
                let _ = fs::remove_file(&to);
                symlink(target, to)?;
            }
        } else {
            fs::copy(from, to)?;
        }
    }
    Ok(())
}
