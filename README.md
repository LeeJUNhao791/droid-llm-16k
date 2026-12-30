# droid-llm-16k

[![CI](https://github.com/LeeJUNhao791/droid-llm-16k/actions/workflows/ci.yml/badge.svg)](https://github.com/LeeJUNhao791/droid-llm-16k/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/droid-llm-16k)](https://github.com/LeeJUNhao791/droid-llm-16k/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

English | [简体中文](README.zh-CN.md)

**Before shipping an on-device LLM APK/AAB/AAR, check in one offline CLI command whether bundled AI runtime native libraries (`llama.cpp`, `ggml`, `LiteRT`, `TFLite`, `ONNX Runtime`, `QNN`, `MediaPipe`, `whisper.cpp`, `DJL tokenizer`) pass 16 KB ELF LOAD alignment & uncompressed ZIP alignment, estimate 16 KB page-padding & KV-cache memory pressure against target device RAM, and parse optional ADB/delegate runtime traces for silent CPU fallback.**

> Stable release [**v0.1.0**](https://github.com/LeeJUNhao791/droid-llm-16k/releases/tag/v0.1.0): install in a fresh virtual environment (`pip install --no-deps .` or `pip install -e .`); GitHub tag `v0.1.0` matches `pyproject.toml` `0.1.0`, and `droid-llm-16k --version` prints `droid-llm-16k 0.1.0`.

![Actual CLI output on synthetic APKs and runtime logs](docs/assets/droid-llm-16k-demo.gif)

*15-second edited replay of actual installed CLI output on synthetic APKs and synthetic logs. RAM is a static estimate; logged tok/s values are synthetic, not measured inference or device PSS. [Illustrative overview](docs/assets/droid-llm-16k-demo.svg).*

---

## Why `droid-llm-16k`?

Shipping on-device LLMs on Android 15+ / Android 16 (16 KB memory page size) fails in three common ways that standard build tools do not catch together:

1. **4 KB-aligned AI native `.so` binaries or misaligned uncompressed ZIP offsets** inside an APK/AAB/AAR cause runtime crashes or Google Play rejection on 16 KB page-size devices.
2. **KV-cache + 16 KB page-padding memory pressure** silently pushes 3B–8B quantized models past foreground app RAM limits on 6 GB–8 GB phones.
3. **Silent CPU fallback** occurs when Qualcomm QNN / HTP, NNAPI, or GPU delegates fail to initialize at runtime and quietly drop inference to CPU at ~4–6 tok/s.

`droid-llm-16k` runs **100% offline** using **Python 3.11+ standard library only** (zero third-party runtime dependencies) with a deterministic 3-state CI exit contract.

---

## Quickstart

### Install from source

```bash
pip install -e .
droid-llm-16k --version
```

Or run directly from the repository without installing:

```bash
PYTHONPATH=src python -m droid_llm_16k --version
```

### Run the 15-second before/after demo

No real APK needed — run the self-contained stdlib demo script ([examples/run_demo.py](examples/run_demo.py)) to generate synthetic 4 KB vs 16 KB APKs and traces in a temporary directory and see exit `1` (`FAIL`) vs exit `0` (`PASS`):

```bash
python -B examples/run_demo.py
```

### Run a pre-flight check

```bash
droid-llm-16k check app-release.apk \
  --model-mb 1800 \
  --context-len 4096 \
  --device-ram-gb 8 \
  --kv-quant q8_0 \
  --trace adb-delegate.log \
  --require-ai-runtime \
  --json \
  --out ./preflight-report
```

- `--json` prints a machine-readable JSON envelope containing input SHA-256, per-library ELF `PT_LOAD` `p_align`, uncompressed ZIP offset, runtime family classification, memory budget breakdown, trace findings, and remediation hints.
- `--out <new-dir>` is **create-only** (refuses an existing directory to prevent accidental overwrite) and writes `report.json` + `report.md`.

---

## Deterministic 3-State CLI Contract

| Exit Code | Status | Meaning |
| --- | --- | --- |
| `0` | `pass` | All checked AI runtime `.so` libraries pass 16 KB ELF64 `PT_LOAD` & uncompressed ZIP alignment, estimated RAM footprint is within budget (when `--model-mb` is given), and no silent CPU fallback is detected (when `--trace` is given). |
| `1` | `fail` | Confirmed 4 KB-aligned AI `.so` (`p_align < 0x4000`), misaligned uncompressed ZIP entry in APK/AAB, static RAM estimate above target usable budget, or confirmed silent CPU fallback in supplied runtime trace. |
| `2` | `unable` | Invalid/corrupted archive, unreadable file, invalid CLI flags, existing `--out` path, or zero AI runtime `.so` libraries found when `--require-ai-runtime` is set. |

---

## Supported AI Runtime Classifiers

| Family | Matched `.so` Filenames (case-insensitive) |
| --- | --- |
| `llama.cpp/ggml` | `libllama*.so`, `libggml*.so`, `libmtmd*.so` |
| `LiteRT/TFLite` | `liblitert*.so`, `libtensorflowlite*.so`, `libtflite*.so`, `libai_edge*.so` |
| `ONNX Runtime` | `libonnxruntime*.so`, `libort*.so` |
| `Qualcomm QNN` | `libqnn*.so`, `libhtp*.so`, `libsnpe*.so` |
| `MediaPipe` | `libmediapipe*.so`, `libllm_inference_engine*.so`, `libtasks_genai*.so` |
| `whisper.cpp` | `libwhisper*.so` |
| `DJL tokenizer` | `libdjl_tokenizer*.so`, `libtokenizers*.so` |

Classification is filename-based and does not prove a backend is loaded at runtime. Pass `--include-non-ai` if you also want non-AI 64-bit `.so` alignment failures to fail the gate.

---

## Honest Scope Boundaries

- **Static pre-flight memory estimate, not device PSS**: The KV-cache & 16 KB page-padding calculation (`--model-mb`, `--context-len`, `--kv-quant`, `--layers`, `--kv-heads`, `--head-dim`, `--device-ram-gb`) is a deterministic static formula to catch obvious OOM misconfigurations before QA. It is **not** a physical-device `dumpsys meminfo` / PSS measurement.
- **Offline trace parser, not live ADB controller**: `--trace <file>` parses exported logcat or runtime text logs offline. `droid-llm-16k` does not invoke `adb` or require a connected device.
- **AAR vs APK/AAB ZIP offsets**: For `.aar` files, ELF64 `PT_LOAD` alignment is enforced, while ZIP payload offsets are reported as informational because AGP repacks `.so` entries when building the final `.apk`/`.aab`.

---

## Development & Tests

```bash
python -B -m unittest discover -s tests -v
```

---

## License & Governance

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CHANGELOG.md](CHANGELOG.md), and [LICENSE](LICENSE) (MIT).
