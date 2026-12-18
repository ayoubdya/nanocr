//! nanocr: PP-OCRv6 small (detection + recognition) on ONNX Runtime, in Rust.
//!
//! Design notes:
//!   * single native binary, no scripting runtime or OpenCV dependency
//!   * PaddleX PP-OCRv6 defaults for detection and recognition
//!   * oversized captures are downscaled for detection only, which bounds the
//!     detector's activation memory (recognition still crops at full res)
//!   * the det and rec sessions are loaded sequentially, never together
//!
//! Usage:
//!   nanocr               capture mode (region picker -> clipboard)
//!   nanocr IMAGE         OCR a PNG/JPEG file to stdout
//!   nanocr - < IMAGE     OCR a PNG/JPEG from stdin to stdout
//!
//! Capture mode works on Wayland desktops through whatever tool the desktop
//! provides: `slurp` + `grim` (wlroots: Hyprland, Sway, river, niri, ...),
//! `spectacle` (KDE Plasma) or the GNOME Shell screenshot D-Bus API /
//! `gnome-screenshot` (GNOME).
//!
//! On first use the PP-OCRv6 small models and ONNX Runtime are downloaded to
//! `${XDG_DATA_HOME:-~/.local/share}/nanocr`; partial downloads go to
//! `${XDG_CACHE_HOME:-~/.cache}/nanocr`.

mod capture;
mod ocr;
mod runtime;

use std::io::Read;

use anyhow::{Context, Result};
use image::RgbImage;

use crate::capture::capture_flow;
use crate::ocr::{decode_image, ocr_image};
use crate::runtime::data_dir;

fn read_image(path: Option<&str>) -> Result<RgbImage> {
    let data = match path {
        Some(p) if p != "-" => std::fs::read(p).with_context(|| format!("reading {p}"))?,
        _ => {
            let mut v = Vec::new();
            std::io::stdin().read_to_end(&mut v)?;
            v
        }
    };
    decode_image(&data)
}

/// True when stdin is a pipe or a regular file (i.e. an image was piped in).
/// When launched from a keybinding, stdin is typically /dev/null or a tty, so
/// those cases fall through to interactive capture mode.
fn stdin_has_image() -> bool {
    use std::os::unix::fs::FileTypeExt;
    match std::fs::metadata("/proc/self/fd/0") {
        Ok(m) => {
            let ft = m.file_type();
            ft.is_file() || ft.is_fifo()
        }
        Err(_) => false,
    }
}

fn run() -> Result<i32> {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.is_empty() && !stdin_has_image() {
        return capture_flow();
    }

    let img = read_image(args.first().map(|s| s.as_str()))?;
    let base = data_dir();
    let threads = std::env::var("NANOCR_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    match ocr_image(img, &base, threads)? {
        Some(text) => {
            println!("{text}");
            Ok(0)
        }
        None => Ok(1),
    }
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("nanocr: {e:#}");
            std::process::exit(2);
        }
    }
}
