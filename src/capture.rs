//! Wayland-generic region capture, clipboard, and notifications.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use anyhow::{bail, Result};

use crate::ocr::{decode_image, ocr_image};
use crate::runtime::{data_dir, ensure_runtime, runtime_ready};

fn command_exists(cmd: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(cmd).is_file()))
        .unwrap_or(false)
}

fn desktop_env() -> String {
    let mut out = String::new();
    for key in ["XDG_CURRENT_DESKTOP", "XDG_SESSION_DESKTOP", "DESKTOP_SESSION"] {
        if let Ok(value) = std::env::var(key) {
            out.push_str(&value.to_lowercase());
            out.push(':');
        }
    }
    out
}

fn kill_freeze(child: &mut Option<Child>) {
    if let Some(mut c) = child.take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

/// Freeze the screen before selecting a region. Only Hyprland offers this.
fn start_freeze() -> Option<Child> {
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_none() || !command_exists("hyprpicker") {
        return None;
    }
    let child = Command::new("hyprpicker")
        .args(["-r", "-z"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok();
    if child.is_some() {
        std::thread::sleep(Duration::from_millis(100));
    }
    child
}

enum Shot {
    Image(Vec<u8>),
    Cancelled,
}

fn temp_png(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "nanocr-{tag}-{}-{}.png",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ))
}

fn read_shot_file(path: &Path) -> Result<Shot> {
    match fs::read(path) {
        Ok(bytes) => Ok(Shot::Image(bytes)),
        Err(_) => Ok(Shot::Cancelled),
    }
}

/// wlroots-family compositors (Hyprland, Sway, river, niri, Wayfire, labwc...).
fn shot_wlroots() -> Option<Result<Shot>> {
    if !command_exists("slurp") || !command_exists("grim") {
        return None;
    }
    let mut freeze = start_freeze();
    let selection = match Command::new("slurp").stderr(Stdio::null()).output() {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => {
            kill_freeze(&mut freeze);
            return Some(Ok(Shot::Cancelled));
        }
    };
    if selection.is_empty() {
        kill_freeze(&mut freeze);
        return Some(Ok(Shot::Cancelled));
    }
    let grim = Command::new("grim")
        .arg("-g")
        .arg(&selection)
        .arg("-")
        .stderr(Stdio::null())
        .output();
    kill_freeze(&mut freeze);
    Some(match grim {
        Ok(o) if o.status.success() => Ok(Shot::Image(o.stdout)),
        Ok(_) => Ok(Shot::Cancelled),
        Err(e) => Err(e.into()),
    })
}

/// KDE Plasma.
fn shot_kde() -> Option<Result<Shot>> {
    if !command_exists("spectacle") {
        return None;
    }
    let tmp = temp_png("kde");
    let _ = fs::remove_file(&tmp);
    let out = Command::new("spectacle")
        .args(["-r", "-b", "-n", "-o"])
        .arg(&tmp)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .output();
    let shot = match out {
        Ok(o) if o.status.success() => read_shot_file(&tmp),
        Ok(_) => Ok(Shot::Cancelled),
        Err(e) => Err(e.into()),
    };
    let _ = fs::remove_file(&tmp);
    Some(shot)
}

enum GnomeSelection {
    Area(i32, i32, i32, i32),
    Cancelled,
    Unavailable,
}

fn parse_gnome_area(out: &str) -> GnomeSelection {
    let Some(inner) = out.trim().strip_prefix('(').and_then(|s| s.strip_suffix(')')) else {
        return GnomeSelection::Unavailable;
    };
    let parts: Vec<&str> = inner.split(',').map(|s| s.trim()).collect();
    if parts.len() != 5 {
        return GnomeSelection::Unavailable;
    }
    match parts[0] {
        "false" => GnomeSelection::Cancelled,
        "true" => {
            let nums: Option<Vec<i32>> = parts[1..].iter().map(|p| p.parse().ok()).collect();
            match nums.as_deref() {
                Some([x, y, w, h]) => GnomeSelection::Area(*x, *y, *w, *h),
                _ => GnomeSelection::Unavailable,
            }
        }
        _ => GnomeSelection::Unavailable,
    }
}

fn parse_gnome_path(out: &str) -> Option<String> {
    let start = out.find('\'')?;
    let rest = &out[start + 1..];
    let end = rest.find('\'')?;
    Some(rest[..end].to_string())
}

/// GNOME Shell screenshot D-Bus API, with `gnome-screenshot` as a fallback.
fn shot_gnome() -> Option<Result<Shot>> {
    if command_exists("gdbus") {
        let selected = Command::new("gdbus")
            .args([
                "--session",
                "--dest",
                "org.gnome.Shell.Screenshot",
                "--object-path",
                "/org/gnome/Shell/Screenshot",
                "--method",
                "org.gnome.Shell.Screenshot.SelectArea",
            ])
            .stderr(Stdio::null())
            .output();
        if let Ok(out) = selected {
            if out.status.success() {
                match parse_gnome_area(&String::from_utf8_lossy(&out.stdout)) {
                    GnomeSelection::Cancelled => return Some(Ok(Shot::Cancelled)),
                    GnomeSelection::Area(x, y, w, h) => {
                        let tmp = temp_png("gnome");
                        let _ = fs::remove_file(&tmp);
                        let saved = Command::new("gdbus")
                            .args([
                                "--session",
                                "--dest",
                                "org.gnome.Shell.Screenshot",
                                "--object-path",
                                "/org/gnome/Shell/Screenshot",
                                "--method",
                                "org.gnome.Shell.Screenshot.ScreenshotArea",
                            ])
                            .arg(x.to_string())
                            .arg(y.to_string())
                            .arg(w.to_string())
                            .arg(h.to_string())
                            .arg("false")
                            .arg(&tmp)
                            .stderr(Stdio::null())
                            .output();
                        if let Ok(out) = saved {
                            if out.status.success() {
                                if tmp.is_file() {
                                    let shot = read_shot_file(&tmp);
                                    let _ = fs::remove_file(&tmp);
                                    return Some(shot);
                                }
                                if let Some(path) =
                                    parse_gnome_path(&String::from_utf8_lossy(&out.stdout))
                                {
                                    if Path::new(&path).is_file() {
                                        return Some(fs::read(&path).map(Shot::Image).map_err(Into::into));
                                    }
                                }
                            }
                        }
                        let _ = fs::remove_file(&tmp);
                        return Some(Err(anyhow::anyhow!(
                            "GNOME Shell failed to save the selected area"
                        )));
                    }
                    GnomeSelection::Unavailable => {}
                }
            }
        }
    }

    if command_exists("gnome-screenshot") {
        let tmp = temp_png("gnome");
        let _ = fs::remove_file(&tmp);
        let out = Command::new("gnome-screenshot")
            .args(["-a", "-f"])
            .arg(&tmp)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .output();
        let shot = match out {
            Ok(o) if o.status.success() => read_shot_file(&tmp),
            Ok(_) => Ok(Shot::Cancelled),
            Err(e) => Err(e.into()),
        };
        let _ = fs::remove_file(&tmp);
        return Some(shot);
    }

    None
}

/// Ask the desktop for a screenshot of a user-selected region.
fn capture_region() -> Result<Shot> {
    let desktop = desktop_env();
    let mut backends: Vec<fn() -> Option<Result<Shot>>> = Vec::new();
    if desktop.contains("kde") {
        backends.extend([shot_kde, shot_wlroots, shot_gnome]);
    } else if desktop.contains("gnome") {
        backends.extend([shot_gnome, shot_wlroots, shot_kde]);
    } else {
        backends.extend([shot_wlroots, shot_kde, shot_gnome]);
    }

    let mut last_error = None;
    for backend in backends {
        match backend() {
            None => continue,
            Some(Ok(Shot::Cancelled)) => return Ok(Shot::Cancelled),
            Some(Ok(shot)) => return Ok(shot),
            Some(Err(e)) => last_error = Some(e),
        }
    }
    Err(last_error.unwrap_or_else(|| {
        anyhow::anyhow!(
            "no supported screenshot tool found (install slurp + grim, spectacle, or gnome-screenshot)"
        )
    }))
}

fn copy_to_clipboard(text: &str) -> Result<()> {
    const TOOLS: &[(&str, &[&str])] = &[
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
    ];
    for (cmd, args) in TOOLS {
        if !command_exists(cmd) {
            continue;
        }
        let Ok(mut child) = Command::new(cmd)
            .args(*args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        if child.wait().map(|s| s.success()).unwrap_or(false) {
            return Ok(());
        }
    }
    bail!("no clipboard tool found (install wl-clipboard)")
}

fn notify(summary: &str) {
    if command_exists("notify-send") {
        let _ = Command::new("notify-send")
            .args(["-a", "nanocr", "-i", "edit-copy", summary])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// Interactive capture: select a region, OCR it, copy the text to the clipboard.
pub fn capture_flow() -> Result<i32> {
    let base = data_dir();
    if !runtime_ready(&base) {
        notify("Downloading OCR models (first run)");
    }
    ensure_runtime(&base)?;

    let shot = match capture_region()? {
        Shot::Cancelled => return Ok(0),
        Shot::Image(bytes) => bytes,
    };
    let img = decode_image(&shot)?;
    let threads = std::env::var("NANOCR_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    let Some(text) = ocr_image(img, &base, threads)? else {
        return Ok(1);
    };

    copy_to_clipboard(&text)?;
    notify("Text copied to clipboard");
    Ok(0)
}
