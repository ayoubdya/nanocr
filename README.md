# PP-OCRv6-rs

`ocr-text` — screen-region OCR with PP-OCRv6 small on ONNX Runtime (Rust, no
Tesseract, no PaddlePaddle, no scripting runtime).

## Modes

- `ocr-text` (no args, stdin not a pipe/file): capture mode — `hyprpicker`
  freeze, `slurp` region, `grim` screenshot, OCR, `wl-copy`, notification.
- `ocr-text IMAGE`: OCR a PNG/JPEG file to stdout.
- `ocr-text - < IMAGE` (or `... | ocr-text`): OCR a PNG/JPEG from stdin to stdout.

Exit status is 0 when text is printed, 1 when no text was found, 2 on error.

## Build & install

```bash
cargo build --release
install -Dm755 target/release/ocr-text ~/.local/bin/ocr-text
```

## Runtime files

Models and the ONNX Runtime shared library are read from
`${XDG_DATA_HOME:-~/.local/share}/ocr-text/`:

- `lib/libonnxruntime.so`
- `models/det/inference.onnx`
- `models/rec/inference.onnx`
- `models/rec/charset.txt`

## Tuning

- `OCR_TEXT_DET_MAX_SIDE` — longest side of the detector input (default 1600);
  larger captures are downscaled for detection only.
- `OCR_TEXT_THREADS` — intra-op threads for ONNX Runtime.
- `OCR_TEXT_DEBUG=1` — print per-stage memory usage to stderr.

## Layout

- `src/main.rs` — OCR pipeline (detection, DB postprocess, perspective crop,
  CTC recognition) and capture flow.
- `bench/` — sample images used for testing.
