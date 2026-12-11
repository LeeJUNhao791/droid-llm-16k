#!/usr/bin/env python3
"""Self-contained before/after demo for droid-llm-16k (Python stdlib only).

Generates two synthetic APKs and two synthetic runtime traces in a temporary
directory, runs ``droid-llm-16k check`` against both, and prints a clean
before/after comparison suitable for a 15-second terminal recording:

  1. BEFORE (demo-bad-4k.apk + bad-trace.log):
     - 4 KB-aligned ``lib/arm64-v8a/libggml-cpu.so`` (``p_align=0x1000``) + misaligned ZIP offset
     - Oversized FP16 KV-cache + 3.2 GiB weights on 8 GiB RAM device
     - Runtime trace with Qualcomm QNN delegate init failure -> silent CPU fallback
     -> Expected exit code: 1 (FAIL)

  2. AFTER (demo-good-16k.apk + good-trace.log):
     - 16 KB-aligned ``lib/arm64-v8a/libllama.so`` (``p_align=0x4000``) + 16 KB-aligned ZIP offset
     - Quantized Q8_0 KV-cache + 1.8 GiB weights within 8 GiB RAM budget
     - Clean NPU runtime trace with no CPU fallback markers
     -> Expected exit code: 0 (PASS)

Note: Both APKs and traces are synthetic fixtures generated locally for
demonstration and CI smoke testing.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import zipfile

PAGE_SIZE_16K = 16384
REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_synthetic_elf64(*, p_align: int, p_memsz: int = 0x5000) -> bytes:
    """Build a minimal valid little-endian AArch64 ELF64 binary with 1 PT_LOAD."""
    e_ident = bytes(
        [
            0x7F,
            ord("E"),
            ord("L"),
            ord("F"),
            2,  # ELFCLASS64
            1,  # ELFDATA2LSB
            1,  # EV_CURRENT
            0,  # ELFOSABI_NONE
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
    )
    elf_header = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        3,    # e_type = ET_DYN
        183,  # e_machine = EM_AARCH64
        1,    # e_version
        0,    # e_entry
        64,   # e_phoff
        0,    # e_shoff
        0,    # e_flags
        64,   # e_ehsize
        56,   # e_phentsize
        1,    # e_phnum
        0,    # e_shentsize
        0,    # e_shnum
        0,    # e_shstrndx
    )
    ph = struct.pack(
        "<IIQQQQQQ",
        1,        # PT_LOAD
        5,        # PF_R | PF_X
        0,        # p_offset
        0,        # p_vaddr
        0,        # p_paddr
        0x1000,   # p_filesz
        p_memsz,  # p_memsz
        p_align,  # p_align
    )
    return elf_header + ph + (b"\x00" * 64)


def _write_synthetic_apk(
    dest: Path,
    *,
    lib_entry: str,
    elf_bytes: bytes,
    align_zip_16k: bool,
) -> Path:
    """Create a synthetic APK with one uncompressed 64-bit native library."""
    with zipfile.ZipFile(dest, "w") as zf:
        info = zipfile.ZipInfo(lib_entry)
        info.compress_type = zipfile.ZIP_STORED
        base_data_offset = zf.fp.tell() + 30 + len(lib_entry.encode("utf-8"))
        rem = base_data_offset % PAGE_SIZE_16K
        if align_zip_16k:
            pad = (PAGE_SIZE_16K - rem) % PAGE_SIZE_16K
            info.extra = b"\x00" * pad
        elif rem == 0:
            info.extra = b"\x00" * 4
        zf.writestr(info, elf_bytes)
    return dest


def _run_cli(args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Invoke ``droid_llm_16k`` via subprocess using local ``src/`` on PYTHONPATH."""
    env = os.environ.copy()
    src_path = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{existing}" if existing else src_path
    )
    return subprocess.run(
        [sys.executable, "-B", "-m", "droid_llm_16k", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def run_demo(*, delay_seconds: float = 0.0) -> tuple[int, int]:
    """Run the before/after demo and return ``(bad_exit_code, good_exit_code)``."""
    bad_trace_text = (
        "05-12 10:14:02.110 W/QnnDelegate: Failed to initialize QNN HTP delegate "
        "(libQnnHtpV75Skel.so not found), falling back to CPU\n"
        "05-12 10:14:02.418 I/llama_android: ggml_backend_cpu: using 4 threads\n"
        "05-12 10:14:04.920 I/llama_android: prompt eval time = 4120.50 ms / 128 tokens "
        "(31.06 tokens per second)\n"
        "05-12 10:14:15.420 I/llama_android: eval time = 10500.00 ms / 52 tokens "
        "(4.95 tokens per second)\n"
    )
    good_trace_text = (
        "05-12 10:21:08.044 I/QnnDelegate: Initialized Qualcomm QNN HTP NPU backend (HTP_V75)\n"
        "05-12 10:21:08.215 I/llama_android: offload: 32/32 layers assigned to QNN HTP\n"
        "05-12 10:21:09.102 I/llama_android: prompt eval time = 380.20 ms / 128 tokens "
        "(336.66 tokens per second)\n"
        "05-12 10:21:11.015 I/llama_android: eval time = 1913.00 ms / 52 tokens "
        "(27.18 tokens per second)\n"
    )

    with tempfile.TemporaryDirectory(prefix="droid-llm-16k-demo-") as tmp:
        tmp_dir = Path(tmp)
        bad_apk = _write_synthetic_apk(
            tmp_dir / "demo-bad-4k.apk",
            lib_entry="lib/arm64-v8a/libggml-cpu.so",
            elf_bytes=_build_synthetic_elf64(p_align=0x1000),
            align_zip_16k=False,
        )
        good_apk = _write_synthetic_apk(
            tmp_dir / "demo-good-16k.apk",
            lib_entry="lib/arm64-v8a/libllama.so",
            elf_bytes=_build_synthetic_elf64(p_align=0x4000),
            align_zip_16k=True,
        )
        bad_trace = tmp_dir / "bad-trace.log"
        good_trace = tmp_dir / "good-trace.log"
        bad_trace.write_text(bad_trace_text, encoding="utf-8")
        good_trace.write_text(good_trace_text, encoding="utf-8")

        print("=" * 76)
        print("droid-llm-16k — 15s Before/After Demo (synthetic APKs & runtime traces)")
        print("=" * 76)

        if delay_seconds > 0:
            time.sleep(delay_seconds)

        print("\n[1/2 BEFORE] 4 KB-aligned libggml-cpu.so + FP16 8K KV-cache + CPU fallback trace")
        print(
            "$ droid-llm-16k check demo-bad-4k.apk --model-mb 3200 --context-len 8192 "
            "--device-ram-gb 8 --kv-quant fp16 --trace bad-trace.log --require-ai-runtime"
        )
        bad_proc = _run_cli(
            [
                "check",
                bad_apk.name,
                "--model-mb",
                "3200",
                "--context-len",
                "8192",
                "--device-ram-gb",
                "8",
                "--kv-quant",
                "fp16",
                "--trace",
                bad_trace.name,
                "--require-ai-runtime",
            ],
            cwd=tmp_dir,
        )
        if bad_proc.stdout:
            print(bad_proc.stdout.rstrip())
        if bad_proc.stderr:
            print(bad_proc.stderr.rstrip(), file=sys.stderr)
        print(f"-> Exit code: {bad_proc.returncode} (expected 1 = FAIL)")

        if delay_seconds > 0:
            time.sleep(delay_seconds)

        print("\n[2/2 AFTER]  16 KB-aligned libllama.so + Q8_0 4K KV-cache + clean NPU trace")
        print(
            "$ droid-llm-16k check demo-good-16k.apk --model-mb 1800 --context-len 4096 "
            "--device-ram-gb 8 --kv-quant q8_0 --trace good-trace.log --require-ai-runtime"
        )
        good_proc = _run_cli(
            [
                "check",
                good_apk.name,
                "--model-mb",
                "1800",
                "--context-len",
                "4096",
                "--device-ram-gb",
                "8",
                "--kv-quant",
                "q8_0",
                "--trace",
                good_trace.name,
                "--require-ai-runtime",
            ],
            cwd=tmp_dir,
        )
        if good_proc.stdout:
            print(good_proc.stdout.rstrip())
        if good_proc.stderr:
            print(good_proc.stderr.rstrip(), file=sys.stderr)
        print(f"-> Exit code: {good_proc.returncode} (expected 0 = PASS)")

        print("\n" + "=" * 76)
        print(
            f"Summary: BEFORE exit={bad_proc.returncode} (FAIL)  ->  "
            f"AFTER exit={good_proc.returncode} (PASS)"
        )
        print("=" * 76)

        return bad_proc.returncode, good_proc.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the self-contained before/after droid-llm-16k terminal demo."
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional pause in seconds between sections for screen recording (default: 0).",
    )
    args = parser.parse_args(argv)
    bad_rc, good_rc = run_demo(delay_seconds=max(0.0, args.delay))
    if bad_rc != 1 or good_rc != 0:
        print(
            f"Demo contract mismatch: expected (1, 0), got ({bad_rc}, {good_rc}).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
