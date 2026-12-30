# Changelog

All notable changes to `droid-llm-16k` will be documented in this file.

## [0.1.0] - 2026-12-30

First stable SemVer release promoted from `v0.1.0-preview.2`.

### Added & Changed
- Promoted package and runtime version to stable `0.1.0` across `pyproject.toml` (`0.1.0rc2` -> `0.1.0` and Trove classifier `Development Status :: 4 - Beta`), `src/droid_llm_16k/__init__.py`, CLI `--version` (`droid-llm-16k 0.1.0`), JSON/Markdown report `tool_version`, and the overview SVG header badge (`docs/assets/droid-llm-16k-demo.svg`).
- Updated `README.md` and `README.zh-CN.md` release badges and notes to target stable `v0.1.0` (`/releases/latest`) while preserving exact 117/117 bilingual line parity.
- Added `.github/workflows/publish-pypi.yml` for PyPI and TestPyPI OIDC Trusted Publishing with unit test gating, `twine check`, and isolated wheel CLI `--version` smoke verification.

### Verification
- Verified offline via `PYTHONPATH=src python -B -m unittest discover -s tests -v` and `python -B examples/run_demo.py` against synthetic ELF64/APK/AAR fixtures and runtime traces.

## [0.1.0-preview.2] - 2026-12-26

### Added & Changed
- **PEP 440 `pyproject.toml` normalization (`7ce2b0d`)**: Normalized packaging version metadata to PEP 440 (`0.1.0rc2` corresponding to `v0.1.0-preview.2`) and aligned `droid-llm-16k --version`, bilingual READMEs, and the overview SVG badge (`docs/assets/droid-llm-16k-demo.svg`).
- **Full 8-piece community governance suite (`56657af` / PR #2 + release alignment)**: Completed the community governance suite with `CODE_OF_CONDUCT.md` (also packaged in `MANIFEST.in`) and `.github/ISSUE_TEMPLATE/feature_request.md` alongside `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, `LICENSE`, `.github/ISSUE_TEMPLATE/bug_report.md`, and `.github/PULL_REQUEST_TEMPLATE.md`.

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
