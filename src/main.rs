//! ocr-text: PP-OCRv6 small (detection + recognition) on ONNX Runtime, in Rust.
//!
//! Design notes:
//!   * single native binary, no scripting runtime or OpenCV dependency
//!   * PaddleX PP-OCRv6 defaults for detection and recognition
//!   * oversized captures are downscaled for detection only, which bounds the
//!     detector's activation memory (recognition still crops at full res)
//!   * the det and rec sessions are loaded sequentially, never together
//!
//! Runtime models and `libonnxruntime.so` live in
//! `${XDG_DATA_HOME:-~/.local/share}/ocr-text/`.
//!
//! Usage:
//!   ocr-text               capture mode (hyprpicker + slurp + grim -> clipboard)
//!   ocr-text IMAGE         OCR a PNG/JPEG file to stdout
//!   ocr-text - < IMAGE     OCR a PNG/JPEG from stdin to stdout

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use image::imageops::{self, FilterType};
use image::RgbImage;
use ort::ep;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

// Detection (PaddleX OCR pipeline defaults for PP-OCRv6, same as the Python version)
// Longest side of the detector input; larger captures are downscaled for
// detection only (recognition still crops the full-resolution image).
const DET_MAX_SIDE: usize = 1600;
const DET_LIMIT_SIDE_LEN: f32 = 64.0;
const DET_MAX_SIDE_LIMIT: f32 = 4000.0;
const DET_THRESH: f32 = 0.3;
const DET_BOX_THRESH: f32 = 0.6;
const DET_UNCLIP_RATIO: f32 = 1.5;
const DET_MAX_CANDIDATES: usize = 3000;
const DET_MIN_SIZE: f32 = 3.0;
const DET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const DET_STD: [f32; 3] = [0.229, 0.224, 0.225];

// Recognition
const REC_HEIGHT: usize = 48;
const REC_BASE_WIDTH: usize = 320;
const REC_MAX_WIDTH: usize = 3200;

#[derive(Clone, Copy, Debug)]
struct Pt {
    x: f32,
    y: f32,
}

const P0: Pt = Pt { x: 0.0, y: 0.0 };

fn dist(a: Pt, b: Pt) -> f32 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt()
}

fn cross(o: Pt, a: Pt, b: Pt) -> f32 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

fn base_dir() -> PathBuf {
    if let Ok(x) = std::env::var("XDG_DATA_HOME") {
        if !x.is_empty() {
            return PathBuf::from(x).join("ocr-text");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".local/share/ocr-text")
}

fn oe<E: std::fmt::Display>(e: E) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

fn debug_mem(tag: &str) {
    if std::env::var_os("OCR_TEXT_DEBUG").is_none() {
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

fn make_session(env: &Environment, path: &Path, threads: Option<usize>) -> Result<Session> {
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

fn decode_image(data: &[u8]) -> Result<RgbImage> {
    let img = image::load_from_memory(data).context("could not decode the image")?;
    Ok(img.to_rgb8())
}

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

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

fn convex_hull(mut pts: Vec<Pt>) -> Vec<Pt> {
    pts.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
    });
    pts.dedup_by(|a, b| a.x == b.x && a.y == b.y);
    if pts.len() <= 2 {
        return pts;
    }
    let mut lower: Vec<Pt> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Pt> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Minimum-area bounding rectangle via rotating calipers over the hull edges.
fn min_area_rect(hull: &[Pt]) -> Option<(f32, [Pt; 4])> {
    let n = hull.len();
    if n == 0 {
        return None;
    }
    if n == 1 {
        return Some((0.0, [hull[0]; 4]));
    }
    let mut best_area = f32::MAX;
    let mut best = [hull[0]; 4];
    for i in 0..n {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % n];
        let (dx, dy) = (p1.x - p0.x, p1.y - p0.y);
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-9 {
            continue;
        }
        let (ux, uy) = (dx / len, dy / len);
        let (vx, vy) = (-uy, ux);
        let (mut min_u, mut max_u) = (f32::MAX, f32::MIN);
        let (mut min_v, mut max_v) = (f32::MAX, f32::MIN);
        for &p in hull {
            let rx = p.x - p0.x;
            let ry = p.y - p0.y;
            let pu = rx * ux + ry * uy;
            let pv = rx * vx + ry * vy;
            min_u = min_u.min(pu);
            max_u = max_u.max(pu);
            min_v = min_v.min(pv);
            max_v = max_v.max(pv);
        }
        let area = (max_u - min_u) * (max_v - min_v);
        if area < best_area {
            best_area = area;
            let cx = p0.x + ux * (min_u + max_u) * 0.5 + vx * (min_v + max_v) * 0.5;
            let cy = p0.y + uy * (min_u + max_u) * 0.5 + vy * (min_v + max_v) * 0.5;
            let hw = (max_u - min_u) * 0.5;
            let hh = (max_v - min_v) * 0.5;
            best = [
                Pt {
                    x: cx - ux * hw - vx * hh,
                    y: cy - uy * hw - vy * hh,
                },
                Pt {
                    x: cx + ux * hw - vx * hh,
                    y: cy + uy * hw - vy * hh,
                },
                Pt {
                    x: cx + ux * hw + vx * hh,
                    y: cy + uy * hw + vy * hh,
                },
                Pt {
                    x: cx - ux * hw + vx * hh,
                    y: cy - uy * hw + vy * hh,
                },
            ];
        }
    }
    Some((best_area, best))
}

/// Order 4 rectangle corners as top-left, top-right, bottom-right, bottom-left
/// (PaddleX `get_mini_boxes` order).
fn order_corners(mut c: [Pt; 4]) -> [Pt; 4] {
    c.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
    });
    let (tl, bl) = if c[0].y <= c[1].y {
        (c[0], c[1])
    } else {
        (c[1], c[0])
    };
    let (tr, br) = if c[2].y <= c[3].y {
        (c[2], c[3])
    } else {
        (c[3], c[2])
    };
    [tl, tr, br, bl]
}

fn point_in_quad(x: f32, y: f32, q: &[Pt; 4]) -> bool {
    let p = Pt { x, y };
    for i in 0..4 {
        if cross(q[i], q[(i + 1) % 4], p) < 0.0 {
            return false;
        }
    }
    true
}

fn box_score(prob: &[f32], w: usize, h: usize, q: &[Pt; 4]) -> f32 {
    let mut xmin = f32::MAX;
    let mut xmax = f32::MIN;
    let mut ymin = f32::MAX;
    let mut ymax = f32::MIN;
    for p in q {
        xmin = xmin.min(p.x);
        xmax = xmax.max(p.x);
        ymin = ymin.min(p.y);
        ymax = ymax.max(p.y);
    }
    let x0 = (xmin.floor() as i64).clamp(0, w as i64 - 1) as usize;
    let x1 = (xmax.ceil() as i64).clamp(0, w as i64 - 1) as usize;
    let y0 = (ymin.floor() as i64).clamp(0, h as i64 - 1) as usize;
    let y1 = (ymax.ceil() as i64).clamp(0, h as i64 - 1) as usize;
    let mut sum = 0f64;
    let mut cnt = 0usize;
    for y in y0..=y1 {
        let row = y * w;
        for x in x0..=x1 {
            if point_in_quad(x as f32, y as f32, q) {
                sum += prob[row + x] as f64;
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        0.0
    } else {
        (sum / cnt as f64) as f32
    }
}

// ---------------------------------------------------------------------------
// Detection
// ---------------------------------------------------------------------------

fn detect_tile_boxes(prob: &[f32], w: usize, h: usize) -> Vec<[Pt; 4]> {
    let mask: Vec<bool> = prob.iter().map(|&p| p > DET_THRESH).collect();
    let mut visited = vec![false; w * h];
    let mut stack: Vec<usize> = Vec::new();
    let mut boxes: Vec<[Pt; 4]> = Vec::new();
    let mut count = 0usize;

    for start in 0..w * h {
        if !mask[start] || visited[start] {
            continue;
        }
        if count >= DET_MAX_CANDIDATES {
            break;
        }
        count += 1;
        visited[start] = true;
        stack.clear();
        stack.push(start);
        let mut pts: Vec<Pt> = Vec::new();
        while let Some(idx) = stack.pop() {
            let x = idx % w;
            let y = idx / w;
            let boundary = x == 0
                || y == 0
                || x + 1 == w
                || y + 1 == h
                || !mask[idx - 1]
                || !mask[idx + 1]
                || !mask[idx - w]
                || !mask[idx + w];
            if boundary {
                pts.push(Pt {
                    x: x as f32,
                    y: y as f32,
                });
            }
            let xa = x.saturating_sub(1);
            let xb = (x + 1).min(w - 1);
            let ya = y.saturating_sub(1);
            let yb = (y + 1).min(h - 1);
            for ny in ya..=yb {
                let row = ny * w;
                for nx in xa..=xb {
                    let ni = row + nx;
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        stack.push(ni);
                    }
                }
            }
        }
        if pts.len() < 3 {
            continue;
        }
        let hull = convex_hull(pts);
        let Some((_, corners)) = min_area_rect(&hull) else {
            continue;
        };
        let q = order_corners(corners);
        let wlen = dist(q[0], q[1]).max(dist(q[3], q[2]));
        let hlen = dist(q[0], q[3]).max(dist(q[1], q[2]));
        if wlen.min(hlen) < DET_MIN_SIZE {
            continue;
        }
        if box_score(prob, w, h, &q) < DET_BOX_THRESH {
            continue;
        }
        if wlen <= 1e-6 || hlen <= 1e-6 {
            continue;
        }
        // unclip: expand the rectangle outwards by area * ratio / perimeter
        let area = wlen * hlen;
        let perim = 2.0 * (wlen + hlen);
        let d = area * DET_UNCLIP_RATIO / perim;
        let new_w = wlen + 2.0 * d;
        let new_h = hlen + 2.0 * d;
        if new_w.min(new_h) < DET_MIN_SIZE + 2.0 {
            continue;
        }
        let cx = (q[0].x + q[1].x + q[2].x + q[3].x) * 0.25;
        let cy = (q[0].y + q[1].y + q[2].y + q[3].y) * 0.25;
        let ux = (q[1].x - q[0].x) / wlen;
        let uy = (q[1].y - q[0].y) / wlen;
        let vx = (q[3].x - q[0].x) / hlen;
        let vy = (q[3].y - q[0].y) / hlen;
        let hw = new_w * 0.5;
        let hh = new_h * 0.5;
        let nb = [
            Pt {
                x: cx - ux * hw - vx * hh,
                y: cy - uy * hw - vy * hh,
            },
            Pt {
                x: cx + ux * hw - vx * hh,
                y: cy + uy * hw - vy * hh,
            },
            Pt {
                x: cx + ux * hw + vx * hh,
                y: cy + uy * hw + vy * hh,
            },
            Pt {
                x: cx - ux * hw + vx * hh,
                y: cy - uy * hw + vy * hh,
            },
        ];
        boxes.push(nb);
    }
    boxes
}

fn sort_boxes(mut boxes: Vec<[Pt; 4]>) -> Vec<[Pt; 4]> {
    boxes.sort_by(|a, b| {
        a[0].y.partial_cmp(&b[0].y)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a[0].x.partial_cmp(&b[0].x).unwrap_or(std::cmp::Ordering::Equal))
    });
    for i in 0..boxes.len().saturating_sub(1) {
        let mut j = i;
        loop {
            if (boxes[j + 1][0].y - boxes[j][0].y).abs() < 10.0 && boxes[j + 1][0].x < boxes[j][0].x {
                boxes.swap(j, j + 1);
                if j == 0 {
                    break;
                }
                j -= 1;
            } else {
                break;
            }
        }
    }
    boxes
}

/// Run detection over one image region. `tile` is the region's pixels,
/// located at `(ox, oy)` in the full image.
fn detect_region(
    sess: &mut Session,
    tile: &RgbImage,
    ox: usize,
    oy: usize,
    img_w: usize,
    img_h: usize,
) -> Result<Vec<[Pt; 4]>> {
    let (tw, th) = (tile.width() as usize, tile.height() as usize);

    // PaddleX pads tiny images to at least 32x32
    let padded;
    let (pw, ph, work_src): (usize, usize, &RgbImage) = if tw + th < 64 {
        let pw = tw.max(32);
        let ph = th.max(32);
        let mut p = RgbImage::new(pw as u32, ph as u32);
        image::imageops::replace(&mut p, tile, 0, 0);
        padded = p;
        (pw, ph, &padded)
    } else {
        (tw, th, tile)
    };

    let mut ratio = if (pw.min(ph) as f32) < DET_LIMIT_SIDE_LEN {
        DET_LIMIT_SIDE_LEN / pw.min(ph) as f32
    } else {
        1.0
    };
    let mut rw = (pw as f32 * ratio) as usize;
    let mut rh = (ph as f32 * ratio) as usize;
    if rw.max(rh) as f32 > DET_MAX_SIDE_LIMIT {
        ratio = DET_MAX_SIDE_LIMIT / rw.max(rh) as f32;
        rw = (rw as f32 * ratio) as usize;
        rh = (rh as f32 * ratio) as usize;
    }
    rw = (((rw as f32 / 32.0).round() as usize) * 32).max(32);
    rh = (((rh as f32 / 32.0).round() as usize) * 32).max(32);
    let resized = if rw != pw || rh != ph {
        imageops::resize(work_src, rw as u32, rh as u32, FilterType::Triangle)
    } else {
        work_src.clone()
    };

    let plane = rw * rh;
    let mut data = vec![0f32; 3 * plane];
    let raw = resized.as_raw();
    for i in 0..plane {
        let r = raw[i * 3] as f32 / 255.0;
        let g = raw[i * 3 + 1] as f32 / 255.0;
        let b = raw[i * 3 + 2] as f32 / 255.0;
        data[i] = (r - DET_MEAN[0]) / DET_STD[0];
        data[plane + i] = (g - DET_MEAN[1]) / DET_STD[1];
        data[2 * plane + i] = (b - DET_MEAN[2]) / DET_STD[2];
    }
    drop(resized);

    let input = Tensor::from_array(([1i64, 3, rh as i64, rw as i64], data)).map_err(oe)?;
    let outputs = sess.run(ort::inputs![input]).map_err(oe)?;
    let (shape, prob) = outputs[0].try_extract_tensor::<f32>().map_err(oe)?;
    if shape.len() != 4 || shape[1] != 1 {
        bail!("unexpected detection output shape: {:?}", &**shape);
    }
    let ph_map = shape[2] as usize;
    let pw_map = shape[3] as usize;
    if ph_map * pw_map != prob.len() {
        bail!("unexpected detection output size");
    }
    let prob = prob.to_vec();
    drop(outputs);

    let local = detect_tile_boxes(&prob, pw_map, ph_map);

    let width_scale = tw as f32 / pw_map as f32;
    let height_scale = th as f32 / ph_map as f32;
    let mut out = Vec::with_capacity(local.len());
    for q in local {
        let mut g = [P0; 4];
        for (k, p) in q.iter().enumerate() {
            let x = (p.x * width_scale).round().clamp(0.0, tw as f32) + ox as f32;
            let y = (p.y * height_scale).round().clamp(0.0, th as f32) + oy as f32;
            g[k] = Pt {
                x: x.clamp(0.0, img_w as f32),
                y: y.clamp(0.0, img_h as f32),
            };
        }
        out.push(g);
    }
    Ok(out)
}

/// Detect text boxes. To bound activation memory, very large captures are
/// downscaled so that the detector input's longest side is at most
/// `DET_MAX_SIDE` pixels; the boxes are then mapped back to original-image
/// coordinates, and recognition crops are still taken at full resolution.
fn detect_all(sess: &mut Session, img: &RgbImage) -> Result<Vec<[Pt; 4]>> {
    let (img_w, img_h) = (img.width() as usize, img.height() as usize);
    let cap: usize = std::env::var("OCR_TEXT_DET_MAX_SIDE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DET_MAX_SIDE);
    let max_side = img_w.max(img_h);
    if max_side > cap {
        let scale = cap as f32 / max_side as f32;
        let sw = ((img_w as f32 * scale).round() as usize).max(1);
        let sh = ((img_h as f32 * scale).round() as usize).max(1);
        let small = imageops::resize(img, sw as u32, sh as u32, FilterType::Triangle);
        let boxes = detect_region(sess, &small, 0, 0, sw, sh)?;
        drop(small);
        debug_mem(&format!("det on {sw}x{sh} (from {img_w}x{img_h})"));
        let sx = img_w as f32 / sw as f32;
        let sy = img_h as f32 / sh as f32;
        let out: Vec<[Pt; 4]> = boxes
            .into_iter()
            .map(|b| {
                b.map(|p| Pt {
                    x: (p.x * sx).clamp(0.0, img_w as f32),
                    y: (p.y * sy).clamp(0.0, img_h as f32),
                })
            })
            .collect();
        Ok(out)
    } else {
        let boxes = detect_region(sess, img, 0, 0, img_w, img_h)?;
        debug_mem(&format!("det on {img_w}x{img_h}"));
        Ok(boxes)
    }
}

// ---------------------------------------------------------------------------
// Recognition
// ---------------------------------------------------------------------------

fn sample_bilinear(img: &RgbImage, x: f32, y: f32, out: &mut [u8; 3]) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let raw = img.as_raw();
    let i00 = ((y0 * w + x0) * 3) as usize;
    let i10 = ((y0 * w + x1) * 3) as usize;
    let i01 = ((y1 * w + x0) * 3) as usize;
    let i11 = ((y1 * w + x1) * 3) as usize;
    for c in 0..3 {
        let a = raw[i00 + c] as f32;
        let b = raw[i10 + c] as f32;
        let d = raw[i01 + c] as f32;
        let e = raw[i11 + c] as f32;
        let top = a + (b - a) * fx;
        let bot = d + (e - d) * fx;
        out[c] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
    }
}

fn rot90_ccw(img: &RgbImage) -> RgbImage {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let src = img.as_raw();
    let mut dst = vec![0u8; src.len()];
    for y in 0..w {
        for x in 0..h {
            // new(y, x) = old(row = x, col = w-1-y)
            let si = (x * w + (w - 1 - y)) * 3;
            let di = (y * h + x) * 3;
            dst[di..di + 3].copy_from_slice(&src[si..si + 3]);
        }
    }
    RgbImage::from_raw(h as u32, w as u32, dst).expect("rot90 buffer size")
}

fn crop_rotate(img: &RgbImage, q: &[Pt; 4]) -> Option<RgbImage> {
    let cw_f = dist(q[0], q[1]).max(dist(q[2], q[3]));
    let ch_f = dist(q[0], q[3]).max(dist(q[1], q[2]));
    let cw = cw_f as i32;
    let ch = ch_f as i32;
    if cw <= 0 || ch <= 0 {
        return None;
    }
    let (cw, ch) = (cw as usize, ch as usize);
    // The quad is a parallelogram (min-area rect), so the inverse map is affine.
    let (tl, tr, bl) = (q[0], q[1], q[3]);
    let du = Pt {
        x: (tr.x - tl.x) / cw as f32,
        y: (tr.y - tl.y) / cw as f32,
    };
    let dv = Pt {
        x: (bl.x - tl.x) / ch as f32,
        y: (bl.y - tl.y) / ch as f32,
    };
    let mut data = vec![0u8; cw * ch * 3];
    for y in 0..ch {
        for x in 0..cw {
            let u = x as f32 + 0.5;
            let v = y as f32 + 0.5;
            let sx = tl.x + du.x * u + dv.x * v - 0.5;
            let sy = tl.y + du.y * u + dv.y * v - 0.5;
            let mut px = [0u8; 3];
            sample_bilinear(img, sx, sy, &mut px);
            let di = (y * cw + x) * 3;
            data[di..di + 3].copy_from_slice(&px);
        }
    }
    let crop = RgbImage::from_raw(cw as u32, ch as u32, data)?;
    if ch as f32 / cw as f32 >= 1.5 {
        Some(rot90_ccw(&crop))
    } else {
        Some(crop)
    }
}

fn rec_preprocess(crop: &RgbImage) -> Result<(Vec<f32>, usize)> {
    let (w, h) = (crop.width() as usize, crop.height() as usize);
    let max_wh_ratio = (REC_BASE_WIDTH as f32 / REC_HEIGHT as f32).max(w as f32 / h as f32);
    let mut img_w = (REC_HEIGHT as f32 * max_wh_ratio) as usize;
    let resized_w;
    if img_w > REC_MAX_WIDTH {
        img_w = REC_MAX_WIDTH;
        resized_w = REC_MAX_WIDTH;
    } else {
        resized_w = img_w.min((REC_HEIGHT as f32 * w as f32 / h as f32).ceil() as usize);
    }
    let resized = imageops::resize(crop, resized_w as u32, REC_HEIGHT as u32, FilterType::Triangle);
    let plane = img_w * REC_HEIGHT;
    let mut data = vec![0f32; 3 * plane];
    let raw = resized.as_raw();
    for y in 0..REC_HEIGHT {
        for x in 0..resized_w {
            let si = (y * resized_w + x) * 3;
            let di = y * img_w + x;
            for c in 0..3 {
                data[c * plane + di] = (raw[si + c] as f32 / 255.0 - 0.5) / 0.5;
            }
        }
    }
    Ok((data, img_w))
}

fn load_charset(base: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(base.join("models/rec/charset.txt"))
        .context("reading charset.txt")?;
    let mut dict: Vec<String> = text
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
        .collect();
    if dict.last().map(|s| s.is_empty()).unwrap_or(false) {
        dict.pop();
    }
    Ok(dict)
}

fn ctc_decode(logits: &[f32], t: usize, classes: usize, dict: &[String]) -> String {
    let mut out = String::new();
    let mut prev = 0usize;
    for ti in 0..t {
        let row = &logits[ti * classes..(ti + 1) * classes];
        let mut best = 0usize;
        let mut bestv = f32::MIN;
        for (c, &v) in row.iter().enumerate() {
            if v > bestv {
                bestv = v;
                best = c;
            }
        }
        if best != 0 && best != prev {
            if best <= dict.len() {
                out.push_str(&dict[best - 1]);
            } else if best == dict.len() + 1 {
                out.push(' ');
            }
        }
        prev = best;
    }
    out
}

fn recognize_one(
    sess: &mut Session,
    crop: &RgbImage,
    dict: &[String],
) -> Result<Option<String>> {
    let (data, img_w) = rec_preprocess(crop)?;
    let input = Tensor::from_array(([1i64, 3, REC_HEIGHT as i64, img_w as i64], data)).map_err(oe)?;
    let outputs = sess.run(ort::inputs![input]).map_err(oe)?;
    let (shape, logits) = outputs[0].try_extract_tensor::<f32>().map_err(oe)?;
    if shape.len() != 3 {
        bail!("unexpected recognition output shape: {:?}", &**shape);
    }
    let t = shape[1] as usize;
    let classes = shape[2] as usize;
    if t * classes != logits.len() {
        bail!("unexpected recognition output size");
    }
    let text = ctc_decode(logits, t, classes, dict);
    if text.trim().is_empty() {
        Ok(None)
    } else {
        Ok(Some(text))
    }
}

// ---------------------------------------------------------------------------

/// OCR an RGB image, returning the joined text (or None if nothing was read).
fn ocr_image(img: RgbImage, base: &Path, threads: Option<usize>) -> Result<Option<String>> {
    let (img_w, img_h) = (img.width() as usize, img.height() as usize);
    if img_w == 0 || img_h == 0 {
        bail!("could not decode the image");
    }

    let lib = base.join("lib/libonnxruntime.so");
    let env = ort::init_from(&lib)
        .with_context(|| format!("loading {}", lib.display()))?
        .with_name("ocr-text")
        .with_telemetry(false)
        .build()
        .map_err(oe)?;

    debug_mem("image decoded");

    // Detection session; dropped before recognition is loaded.
    let boxes = {
        let mut det = make_session(&env, &base.join("models/det/inference.onnx"), threads)?;
        debug_mem("det session loaded");
        let b = detect_all(&mut det, &img)?;
        debug_mem("detection done");
        b
    };
    debug_mem("det session dropped");
    if boxes.is_empty() {
        return Ok(None);
    }
    let boxes = sort_boxes(boxes);

    let dict = load_charset(base)?;
    let mut rec = make_session(&env, &base.join("models/rec/inference.onnx"), threads)?;
    debug_mem("rec session loaded");
    let mut texts: Vec<String> = Vec::new();
    for b in &boxes {
        let Some(crop) = crop_rotate(&img, b) else {
            continue;
        };
        if let Some(text) = recognize_one(&mut rec, &crop, &dict)? {
            texts.push(text);
        }
    }
    debug_mem("recognition done");
    if texts.is_empty() {
        Ok(None)
    } else {
        Ok(Some(texts.join("\n")))
    }
}

fn kill_freeze(child: &mut Option<Child>) {
    if let Some(mut c) = child.take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

/// Interactive capture: freeze screen, select a region, OCR it, copy to clipboard.
fn capture_flow() -> Result<i32> {
    let mut freeze = Command::new("hyprpicker")
        .args(["-r", "-z"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok();
    std::thread::sleep(Duration::from_millis(100));

    let selection = match Command::new("slurp").stderr(Stdio::null()).output() {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => {
            kill_freeze(&mut freeze);
            return Ok(0);
        }
    };
    if selection.is_empty() {
        kill_freeze(&mut freeze);
        return Ok(0);
    }

    let grim = Command::new("grim")
        .arg("-g")
        .arg(&selection)
        .arg("-")
        .stderr(Stdio::null())
        .output();
    kill_freeze(&mut freeze);
    let grim = match grim {
        Ok(o) if o.status.success() => o,
        _ => return Ok(1),
    };

    let img = decode_image(&grim.stdout)?;
    let base = base_dir();
    let threads = std::env::var("OCR_TEXT_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    let Some(text) = ocr_image(img, &base, threads)? else {
        return Ok(1);
    };

    if let Ok(mut child) = Command::new("wl-copy").stdin(Stdio::piped()).spawn() {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        let _ = child.wait();
    }

    let title = Command::new("omarchy-i18n")
        .arg("capture.textCopied")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Text copied".to_string());
    let _ = Command::new("omarchy-notification-send")
        .arg("-g")
        .arg("󰴑")
        .arg(&title)
        .spawn()
        .and_then(|mut c| c.wait());

    Ok(0)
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
    let base = base_dir();
    let threads = std::env::var("OCR_TEXT_THREADS")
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
            eprintln!("ocr-text: {e:#}");
            std::process::exit(2);
        }
    }
}
