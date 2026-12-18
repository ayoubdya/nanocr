//! XDG paths, first-run model/runtime downloads, and ONNX Runtime setup.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use ort::ep;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use sha2::{Digest, Sha256};

fn xdg_dir(env: &str, fallback: &str) -> PathBuf {
    if let Some(value) = std::env::var_os(env) {
        let path = PathBuf::from(value);
        if path.is_absolute() {
            return path;
        }
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    home.join(fallback)
}

pub fn data_dir() -> PathBuf {
    xdg_dir("XDG_DATA_HOME", ".local/share").join("nanocr")
}

fn cache_dir() -> PathBuf {
    xdg_dir("XDG_CACHE_HOME", ".cache").join("nanocr")
}

// ---------------------------------------------------------------------------
// Runtime assets (downloaded on first use)
// ---------------------------------------------------------------------------

/// Recognition dictionary, one character per line (index 0 is the CTC blank).
struct Asset {
    label: &'static str,
    url: &'static str,
    rel: &'static str,
    size: u64,
    sha256: &'static str,
}

const MODELS: &[Asset] = &[
    Asset {
        label: "PP-OCRv6 small detection model",
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/main/inference.onnx",
        rel: "models/det/inference.onnx",
        size: 9_880_512,
        sha256: "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
    },
    Asset {
        label: "PP-OCRv6 small recognition model",
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main/inference.onnx",
        rel: "models/rec/inference.onnx",
        size: 21_159_378,
        sha256: "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
    },
];

const ORT_VERSION: &str = "1.32.0";
const ORT_URL: &str = "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz";
const ORT_TGZ_SIZE: u64 = 13_425_244;
const ORT_TGZ_SHA256: &str = "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503";
const ORT_LIB_SHA256: &str = "4213d6d8c42ac4754865849cb139d31fc39127db6a326babf90bbc81a6eb52fc";

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

/// Download `url` to `dest`, verifying the byte count and SHA-256.
fn download_to(url: &str, dest: &Path, size: u64, sha256: &str) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let response = ureq::get(url)
        .set("User-Agent", concat!("nanocr/", env!("CARGO_PKG_VERSION")))
        .call()
        .with_context(|| format!("downloading {url}"))?;
    let mut reader = response.into_reader();
    let mut file = fs::File::create(dest).with_context(|| format!("creating {}", dest.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n])?;
    }
    file.sync_all()?;
    drop(file);

    let fail = |msg: String| -> Result<()> {
        let _ = fs::remove_file(dest);
        bail!(msg)
    };
    if total != size {
        return fail(format!(
            "download size mismatch: expected {size} bytes, got {total}"
        ));
    }
    let got = hex(&hasher.finalize());
    if got != sha256 {
        return fail(format!("checksum mismatch: expected {sha256}, got {got}"));
    }
    Ok(())
}

fn ensure_asset(base: &Path, asset: &Asset) -> Result<()> {
    let path = base.join(asset.rel);
    if let Ok(meta) = fs::metadata(&path) {
        if meta.len() == asset.size {
            return Ok(());
        }
    }
    eprintln!(
        "nanocr: downloading {} ({:.1} MB)...",
        asset.label,
        asset.size as f64 / 1_000_000.0
    );
    let tmp = path.with_file_name(format!(
        ".{}.part-{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("model"),
        std::process::id()
    ));
    download_to(asset.url, &tmp, asset.size, asset.sha256)?;
    fs::rename(&tmp, &path).with_context(|| format!("installing {}", path.display()))?;
    eprintln!("nanocr: installed {}", path.display());
    Ok(())
}

fn ensure_onnxruntime(base: &Path) -> Result<()> {
    let lib = base.join("lib/libonnxruntime.so");
    if lib.is_file() {
        return Ok(());
    }
    eprintln!(
        "nanocr: downloading ONNX Runtime {ORT_VERSION} ({:.1} MB)...",
        ORT_TGZ_SIZE as f64 / 1_000_000.0
    );
    let cache = cache_dir().join("downloads");
    fs::create_dir_all(&cache)?;
    let tgz = cache.join(format!("onnxruntime-linux-x64-{ORT_VERSION}.tgz"));
    let tgz_tmp = cache.join(format!(
        ".onnxruntime-linux-x64-{ORT_VERSION}.tgz.part-{}",
        std::process::id()
    ));
    download_to(ORT_URL, &tgz_tmp, ORT_TGZ_SIZE, ORT_TGZ_SHA256)?;
    fs::rename(&tgz_tmp, &tgz)?;

    let extract = cache.join(format!("extract-{}", std::process::id()));
    let _ = fs::remove_dir_all(&extract);
    fs::create_dir_all(&extract)?;
    let member = format!("onnxruntime-linux-x64-{ORT_VERSION}/lib/libonnxruntime.so.{ORT_VERSION}");
    let status = Command::new("tar")
        .arg("-xzf")
        .arg(&tgz)
        .arg("-C")
        .arg(&extract)
        .arg("--strip-components=2")
        .arg(&member)
        .status()
        .context("running tar (needed to unpack ONNX Runtime)")?;
    if !status.success() {
        let _ = fs::remove_dir_all(&extract);
        bail!("tar failed to unpack ONNX Runtime");
    }
    let extracted = extract.join(format!("libonnxruntime.so.{ORT_VERSION}"));
    let got = file_sha256(&extracted)?;
    if got != ORT_LIB_SHA256 {
        let _ = fs::remove_dir_all(&extract);
        bail!("ONNX Runtime checksum mismatch: expected {ORT_LIB_SHA256}, got {got}");
    }
    fs::create_dir_all(base.join("lib"))?;
    if fs::rename(&extracted, &lib).is_err() {
        fs::copy(&extracted, &lib)?;
    }
    let _ = fs::remove_dir_all(&extract);
    let _ = fs::remove_file(&tgz);
    eprintln!("nanocr: installed {}", lib.display());
    Ok(())
}

pub fn runtime_ready(base: &Path) -> bool {
    MODELS.iter().all(|a| base.join(a.rel).is_file())
        && base.join("lib/libonnxruntime.so").is_file()
}

pub fn ensure_runtime(base: &Path) -> Result<()> {
    for asset in MODELS {
        ensure_asset(base, asset)?;
    }
    ensure_onnxruntime(base)
}

pub fn oe<E: std::fmt::Display>(e: E) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

pub fn debug_mem(tag: &str) {
    if std::env::var_os("NANOCR_DEBUG").is_none() {
        return;
    }
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        let rss = s
            .lines()
            .find(|l| l.starts_with("VmRSS:"))
            .unwrap_or("VmRSS: ?");
        let hwm = s
            .lines()
            .find(|l| l.starts_with("VmHWM:"))
            .unwrap_or("VmHWM: ?");
        eprintln!("[mem] {tag:24} {rss}  {hwm}");
    }
}

pub fn make_session(env: &Environment, path: &Path, threads: Option<usize>) -> Result<Session> {
    let mut builder = Session::builder(env)
        .map_err(oe)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(oe)?
        .with_memory_pattern(false)
        .map_err(oe)?
        .with_execution_providers([ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(oe)?;
    if let Some(n) = threads {
        builder = builder.with_intra_threads(n).map_err(oe)?;
    }
    builder.commit_from_file(path).map_err(oe)
}
