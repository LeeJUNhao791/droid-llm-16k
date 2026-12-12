# Changelog

All notable changes to `droid-llm-16k` will be documented in this file.

## [0.1.0-preview.1] - 2026-12-12

### Added
- Pure-Python ELF64 `PT_LOAD` `p_align` parser and uncompressed ZIP 16 KB offset verifier for `.apk`, `.aab`, and `.aar` artifacts (`elf_zip.py`).
- AI runtime native library classifier covering `llama.cpp/ggml`, `LiteRT/TFLite`, `ONNX Runtime`, `Qualcomm QNN`, `MediaPipe`, `whisper.cpp`, and `DJL tokenizer`.
- Deterministic static 16 KB page-padding and KV-cache RAM pressure estimator (`memory_budget.py`) supporting `fp16`, `q8_0`, and `q4_0` KV-cache quantization.
- Offline ADB logcat / delegate trace prober (`trace_probe.py`) for silent CPU fallback detection and `prefill`/`decode` tok/s extraction.
- Deterministic 3-state CLI (`0` pass, `1` fail, `2` unable) with `--json`, `--require-ai-runtime`, `--include-non-ai`, and create-only `--out <new-dir>` (`report.json` + `report.md`).
- Runnable before/after 15-second demo script (`examples/run_demo.py`) and 22-test `unittest` suite using synthetic ELF64 binaries and synthetic ZIP/APK/AAR fixtures.
- A 15-second edited GIF replay of actual installed CLI stdout, explicitly labeled as synthetic APK/log input and static memory estimates; the original illustrative SVG is retained.
- Chinese runtime filename classifier table and source-distribution resources, including the runnable example and test fixtures.
