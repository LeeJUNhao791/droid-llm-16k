# droid-llm-16k

[![CI](https://github.com/LeeJUNhao791/droid-llm-16k/actions/workflows/ci.yml/badge.svg)](https://github.com/LeeJUNhao791/droid-llm-16k/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/droid-llm-16k)](https://github.com/LeeJUNhao791/droid-llm-16k/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) | 简体中文

**在发布端侧大模型 Android APK/AAB/AAR 之前，用一条离线 CLI 命令检查打包的 AI 推理原生库（`llama.cpp`、`ggml`、`LiteRT`、`TFLite`、`ONNX Runtime`、`QNN`、`MediaPipe`、`whisper.cpp`、`DJL tokenizer`）是否满足 16 KB ELF LOAD 对齐与未压缩 ZIP 偏移对齐，估算 16 KB 页填充与 KV-Cache 内存压力，并解析可选的 ADB/Delegate 运行日志以捕获静默回退 CPU 问题。**

> 稳定版 [**v0.1.0**](https://github.com/LeeJUNhao791/droid-llm-16k/releases/tag/v0.1.0)：建议在全新虚拟环境中安装（`pip install --no-deps .` 或 `pip install -e .`）；GitHub 标签 `v0.1.0` 与 `pyproject.toml` 中的 `0.1.0` 一致，`droid-llm-16k --version` 输出 `droid-llm-16k 0.1.0`。

![合成 APK 与日志上的实际 CLI 输出](docs/assets/droid-llm-16k-demo.gif)

*实际安装后 CLI 输出的 15 秒剪辑回放，输入 APK 与日志均为合成样例。内存为静态估算，日志中的 tok/s 为合成数值，不是真实推理速度或设备 PSS 实测。[原流程示意图](docs/assets/droid-llm-16k-demo.svg)。*

---

## 为什么需要 `droid-llm-16k`？

在 Android 15+ / Android 16（16 KB 内存页）设备上发布端侧 LLM 应用时，最容易在上线前踩中三类隐蔽问题：

1. **AI 推理 `.so` 仍是 4 KB 对齐，或 APK/AAB 中未压缩 ZIP 数据偏移未按 16 KB 对齐**：导致 16 KB 设备运行崩溃或 Play 商店审核被拒。
2. **KV-Cache 与 16 KB 页填充带来的内存膨胀**：3B–8B 量化模型叠加长上下文极易突破 6 GB–8 GB 手机的前台应用可用内存上限，触发 LMKD OOM。
3. **Delegate 静默回退到 CPU**：Qualcomm QNN/HTP、NNAPI 或 GPU delegate 初始化失败后静默退化到 CPU 推理，吞吐骤降至个位数 tok/s。

`droid-llm-16k` **完全离线运行**，仅依赖 **Python 3.11+ 标准库**（零第三方运行时依赖），提供确定性的三态 CI 退出码契约。

---

## 快速开始

### 从源码安装

```bash
pip install -e .
droid-llm-16k --version
```

或无需安装直接运行：

```bash
PYTHONPATH=src python -m droid_llm_16k --version
```

### 运行 15 秒前后对比演示

无需准备真实 APK，运行自包含标准库演示脚本 [examples/run_demo.py](examples/run_demo.py)，会在临时目录生成合成的 4 KB 与 16 KB APK 及日志并展示退出码 `1`（`FAIL`）与 `0`（`PASS`）的对比：

```bash
python -B examples/run_demo.py
```

### 执行发版前检查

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

- `--json`：输出机器可读 JSON 报告，包含产物 SHA-256、逐个 `.so` 的 ELF `PT_LOAD` `p_align`、未压缩 ZIP 偏移、AI 运行时分类、内存预算拆解、日志回退命中项与修复建议。
- `--out <new-dir>`：**仅创建新目录**（若目标路径已存在则拒绝覆写并返回退出码 `2`），写入 `report.json` 与 `report.md`。

---

## 确定性三态 CLI 契约

| 退出码 | 状态 | 含义 |
| --- | --- | --- |
| `0` | `pass` | 所有受检 AI 运行时 `.so` 均通过 16 KB ELF64 `PT_LOAD` 与未压缩 ZIP 对齐检查，静态内存估算在目标设备预算内（指定 `--model-mb` 时），且运行日志无静默 CPU 回退（指定 `--trace` 时）。 |
| `1` | `fail` | 检测到 4 KB 对齐的 AI `.so`（`p_align < 0x4000`）、APK/AAB 未压缩 ZIP 偏移未对齐、静态内存估算超出预算，或日志中存在确认的静默 CPU 回退。 |
| `2` | `unable` | 产物损坏/不可读、参数非法、`--out` 目录已存在，或启用 `--require-ai-runtime` 时未发现任何 AI 运行时 `.so`。 |

---

## 支持的 AI 运行时文件名分类

| 分类 | 匹配的 `.so` 文件名（不区分大小写） |
| --- | --- |
| `llama.cpp/ggml` | `libllama*.so`、`libggml*.so`、`libmtmd*.so` |
| `LiteRT/TFLite` | `liblitert*.so`、`libtensorflowlite*.so`、`libtflite*.so`、`libai_edge*.so` |
| `ONNX Runtime` | `libonnxruntime*.so`、`libort*.so` |
| `Qualcomm QNN` | `libqnn*.so`、`libhtp*.so`、`libsnpe*.so` |
| `MediaPipe` | `libmediapipe*.so`、`libllm_inference_engine*.so`、`libtasks_genai*.so` |
| `whisper.cpp` | `libwhisper*.so` |
| `DJL tokenizer` | `libdjl_tokenizer*.so`、`libtokenizers*.so` |

分类依据文件名，不证明库已加载或实际使用了对应推理后端。若还需让非 AI 的 64 位 `.so` 对齐失败阻断检查，可使用 `--include-non-ai`。

---

## 边界说明（诚实声明）

- **静态预估而非真机 PSS 实测**：KV-Cache 与 16 KB 页填充内存估算属于确定性静态公式预检，用于在进入真机测试前尽早拦截明显 OOM 配置，**不能替代**真机 `dumpsys meminfo` / PSS 实测。
- **离线日志解析而非真机 ADB 控制**：`--trace <file>` 仅离线分析导出的 logcat/delegate 文本日志，不调用 `adb`，不依赖连接真机。
- **AAR 与 APK/AAB 的 ZIP 偏移差异**：`.aar` 会严格校验 ELF64 `PT_LOAD` 对齐，但 ZIP 偏移仅作信息展示（因为 AGP 打包最终 `.apk`/`.aab` 时会重新封装 `.so`）。

---

## 运行单元测试

```bash
python -B -m unittest discover -s tests -v
```

---

## 许可证与社区治理

另见 [CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md)、[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)、[CHANGELOG.md](CHANGELOG.md) 与 [LICENSE](LICENSE)（MIT）。
