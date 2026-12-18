# nanocr

`nanocr` — fast, low-memory screen-region and image OCR with PP-OCRv6 small
on ONNX Runtime (Rust, no Tesseract, no PaddlePaddle, no scripting runtime).

## Demo

Select a screen region with the region picker and paste the recognized text
into any editor:

![Screen-region capture and paste demo](assets/demo.gif)

[Watch the full-resolution MP4](assets/demo.mp4) (1080p60, 9 s).

## Modes

- `nanocr` (no args, stdin not a pipe/file): capture mode — region picker,
  OCR, clipboard (`wl-copy`), notification. Uses `slurp` + `grim` on
  wlroots-family compositors (Hyprland/Sway/river/niri), `spectacle` on KDE
  Plasma, or the GNOME Shell D-Bus screenshot API / `gnome-screenshot`.
- `nanocr IMAGE`: OCR a PNG/JPEG file to stdout.
- `nanocr - < IMAGE` (or `... | nanocr`): OCR a PNG/JPEG from stdin to stdout.

Exit status is 0 when text is printed, 1 when no text was found, 2 on error.

## Install

From crates.io:

```bash
cargo install nanocr
```

From source:

```bash
cargo build --release
install -Dm755 target/release/nanocr ~/.local/bin/nanocr
```

## Runtime files

Models and the ONNX Runtime shared library are downloaded automatically on
first use (checksum-verified, then installed atomically) into
`${XDG_DATA_HOME:-~/.local/share}/nanocr/`:

- `lib/libonnxruntime.so` (ONNX Runtime 1.32.0)
- `models/det/inference.onnx` (PP-OCRv6 small det, 9.9 MB)
- `models/rec/inference.onnx` (PP-OCRv6 small rec, 21.2 MB)

Partial downloads use `${XDG_CACHE_HOME:-~/.cache}/nanocr/`. The recognition
charset is embedded in the binary, so no separate download is needed.

## Performance

Measured on Linux x86_64, AMD Ryzen 5 5500 (12 threads), 15 GiB RAM, release
build (LTO, stripped, binary 2.9 MB), ONNX Runtime 1.32.0, PP-OCRv6 small.
Times are wall clock, median of 5 warm runs per image via `fork` + `wait4`;
peak RSS is `ru_maxrss`. Benchmark images are in `bench/`.

| Image | Size | Time (median) | Peak RSS |
|---|---:|---:|---:|
| `small.png` | 10 KB | 0.18 s | 99 MB |
| `japanese.png` | 15 KB | 0.20 s | 93 MB |
| `dark.png` | 82 KB | 0.23 s | 111 MB |
| `white.png` | 64 KB | 0.32 s | 114 MB |
| `4k.png` | 120 KB | 0.94 s | 266 MB |
| `ui.png` | 260 KB | 0.95 s | 246 MB |

Steady-state range across the benchmark set: **0.18–0.95 s** and
**93–266 MB** peak RSS.

Compared with the earlier Python/PaddleOCR implementation of the same
pipeline (same models and preprocessing):

- Peak RSS: 172–1195 MB (Python) → 93–266 MB (Rust), about 4–5× lower.
- Latency: 0.65–4.03 s (Python) → 0.18–0.95 s (Rust), about 3–4× faster.
- 4K capture: 4.03 s / 1195 MB → 0.94 s / 266 MB.

Memory stays bounded by design:

- Detection input is capped at 1600 px on the longest side when the capture
  is larger; oversized screenshots are downscaled for detection only.
- Recognition crops use the full-resolution image and run at 48 px height.
- Detection and recognition sessions are loaded sequentially and never held
  in memory together.
- ONNX Runtime CPU arena allocator is disabled and the memory pattern is off.

## Tuning

- `NANOCR_DET_MAX_SIDE` — longest side of the detector input (default 1600);
  larger captures are downscaled for detection only.
- `NANOCR_THREADS` — intra-op threads for ONNX Runtime (default: ORT's choice).
- `NANOCR_DEBUG=1` — print per-stage RSS/HWM memory usage to stderr.

## Layout

- `src/main.rs` — CLI dispatch and image input.
- `src/ocr.rs` — OCR pipeline (detection, DB postprocess, perspective crop,
  CTC recognition); charset embedded from `assets/charset.txt`.
- `src/runtime.rs` — XDG paths, first-run model/runtime downloads, ORT setup.
- `src/capture.rs` — Wayland region capture, clipboard, notifications.
- `bench/` — sample images used for benchmarking and testing.

## License

MIT
