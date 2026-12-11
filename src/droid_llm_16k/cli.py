"""Command-line interface and report renderers for droid-llm-16k."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Sequence

from droid_llm_16k import __version__
from droid_llm_16k.elf_zip import (
    ArchiveInspectionError,
    ArchiveReport,
    inspect_archive,
)
from droid_llm_16k.memory_budget import (
    DEFAULT_CONTEXT_LEN,
    DEFAULT_DEVICE_RAM_GB,
    DEFAULT_HEAD_DIM,
    DEFAULT_KV_HEADS,
    DEFAULT_KV_QUANT,
    DEFAULT_LAYERS,
    DEFAULT_RUNTIME_OVERHEAD_MB,
    DEFAULT_USABLE_RAM_RATIO,
    KV_QUANT_BYTES_PER_ELEM,
    MemoryBudgetConfigError,
    MemoryBudgetReport,
    estimate_memory_budget,
)
from droid_llm_16k.trace_probe import (
    TraceProbeError,
    TraceProbeReport,
    probe_trace_file,
)

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_UNABLE = 2
SCHEMA_VERSION = "1.0"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="droid-llm-16k",
        description=(
            "Offline pre-flight gate for Android on-device LLM artifacts: "
            "16 KB ELF/ZIP alignment, KV-cache RAM budget estimation, and "
            "delegate CPU-fallback trace probing."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")
    check_parser = subparsers.add_parser(
        "check",
        help="Inspect an APK, AAB, or AAR artifact against 16 KB & LLM pre-flight checks.",
    )
    check_parser.add_argument(
        "artifact",
        help="Path to the Android .apk, .aab, or .aar artifact to inspect.",
    )
    check_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report to stdout.",
    )
    check_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Create-only output directory for report.json and report.md (refuses existing path).",
    )
    check_parser.add_argument(
        "--require-ai-runtime",
        action="store_true",
        help="Return exit 2 (unable) if zero AI runtime .so libraries are found in the archive.",
    )
    check_parser.add_argument(
        "--include-non-ai",
        action="store_true",
        help="Also fail the gate if non-AI 64-bit .so libraries fail 16 KB ELF or ZIP checks.",
    )
    check_parser.add_argument(
        "--model-mb",
        type=float,
        default=None,
        help="Quantized model weight size in MiB (enables deterministic KV-cache & 16 KB RAM budget gate).",
    )
    check_parser.add_argument(
        "--context-len",
        type=int,
        default=DEFAULT_CONTEXT_LEN,
        help=f"Context length in tokens (default: {DEFAULT_CONTEXT_LEN}).",
    )
    check_parser.add_argument(
        "--device-ram-gb",
        type=float,
        default=DEFAULT_DEVICE_RAM_GB,
        help=f"Target device physical RAM in GiB (default: {DEFAULT_DEVICE_RAM_GB:g}).",
    )
    check_parser.add_argument(
        "--usable-ram-ratio",
        type=float,
        default=DEFAULT_USABLE_RAM_RATIO,
        help=(
            f"Conservative fraction of device RAM usable by one foreground app "
            f"(default: {DEFAULT_USABLE_RAM_RATIO})."
        ),
    )
    check_parser.add_argument(
        "--kv-quant",
        choices=sorted(KV_QUANT_BYTES_PER_ELEM.keys()),
        default=DEFAULT_KV_QUANT,
        help=f"KV-cache quantization format (default: {DEFAULT_KV_QUANT}).",
    )
    check_parser.add_argument(
        "--layers",
        type=int,
        default=DEFAULT_LAYERS,
        help=f"Transformer layer count (default: {DEFAULT_LAYERS}).",
    )
    check_parser.add_argument(
        "--kv-heads",
        type=int,
        default=DEFAULT_KV_HEADS,
        help=f"Key-Value head count for GQA/MHA (default: {DEFAULT_KV_HEADS}).",
    )
    check_parser.add_argument(
        "--head-dim",
        type=int,
        default=DEFAULT_HEAD_DIM,
        help=f"Dimension per attention head (default: {DEFAULT_HEAD_DIM}).",
    )
    check_parser.add_argument(
        "--runtime-overhead-mb",
        type=float,
        default=DEFAULT_RUNTIME_OVERHEAD_MB,
        help=(
            f"Baseline ART/native runtime & scratch buffer overhead in MiB "
            f"(default: {DEFAULT_RUNTIME_OVERHEAD_MB:g})."
        ),
    )
    check_parser.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="Optional ADB logcat or delegate runtime trace text file to scan for silent CPU fallback.",
    )
    return parser


def _collect_remediation_hints(
    archive: ArchiveReport,
    memory: MemoryBudgetReport,
    trace: TraceProbeReport,
    include_non_ai: bool,
) -> list[str]:
    hints: list[str] = []
    relevant_libs = [
        lib
        for lib in archive.libraries
        if lib.status == "fail" and (lib.is_ai_runtime or include_non_ai)
    ]

    has_elf_fail = any(
        (not lib.elf.valid_elf) or (lib.elf.elf_16k_aligned is False)
        for lib in relevant_libs
    )
    has_zip_fail = any(
        lib.zip_check_enforced and (lib.zip_16k_aligned is False)
        for lib in relevant_libs
    )

    if has_elf_fail:
        hints.append(
            "Rebuild failing 64-bit native libraries with Android NDK r28+ (default 16 KB alignment) "
            "or pass linker flag `-Wl,-z,max-page-size=16384` (and `-Wl,-z,common-page-size=16384`) "
            "when compiling llama.cpp, LiteRT, ONNX Runtime, or vendor SDKs."
        )
    if has_zip_fail:
        hints.append(
            "Re-align uncompressed native libraries to 16 KB boundaries using AGP 8.5.1+ "
            "or `zipalign -P 16 -v 4 in.apk out.apk` before signing."
        )
    if memory.status == "fail":
        hints.append(
            "Reduce estimated peak RAM by quantizing KV-cache (`--kv-quant q8_0` or `q4_0`), "
            "lowering `--context-len`, using a smaller weight quantization (e.g. Q4_K_M / IQ4_XS), "
            "or targeting higher-RAM device tiers."
        )
    if trace.status == "fail":
        hints.append(
            "Inspect delegate initialization errors in the supplied runtime trace: verify matching "
            "Qualcomm QNN / HTP skel libraries, GPU/Vulkan driver support, or LiteRT delegate ABI "
            "compatibility so inference does not silently fall back to CPU."
        )
    return hints


def _render_markdown(envelope: dict[str, object]) -> str:
    lines: list[str] = []
    status = str(envelope["status"]).upper()
    lines.append(f"# droid-llm-16k Report ({status})")
    lines.append("")
    lines.append(f"- **Tool Version:** `{envelope['tool_version']}`")
    lines.append(f"- **Schema Version:** `{envelope['schema_version']}`")
    lines.append(f"- **Exit Code:** `{envelope['exit_code']}` (`{envelope['status']}`)")
    lines.append(f"- **Generated (UTC):** `{envelope['generated_at_utc']}`")

    if envelope.get("error"):
        lines.append("")
        lines.append("## Error")
        lines.append("")
        lines.append(f"> {envelope['error']}")
        return "\n".join(lines) + "\n"

    archive = envelope["archive"]
    assert isinstance(archive, dict)
    lines.append(f"- **Artifact:** `{archive['artifact_path']}` (`{archive['artifact_type']}`)")
    lines.append(f"- **SHA-256:** `{archive['sha256']}`")
    lines.append(
        f"- **Native Libraries:** {archive['total_so_count']} total, "
        f"{archive['ai_runtime_so_count']} AI runtime "
        f"({archive['failed_ai_so_count']} AI failed)"
    )

    lines.append("")
    lines.append("## Native Libraries (16 KB ELF & ZIP Alignment)")
    lines.append("")
    libs = archive["libraries"]
    assert isinstance(libs, list)
    if not libs:
        lines.append("_No `.so` libraries found in archive._")
    else:
        lines.append(
            "| Library | ABI | Runtime Family | ELF `min p_align` | ZIP Offset | Status |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for lib in libs:
            elf = lib["elf"]
            min_align = elf["min_p_align_hex"] or "n/a"
            if lib["compressed"]:
                zip_cell = "compressed"
            elif lib["zip_data_offset_hex"] is not None:
                mark = "16K OK" if lib["zip_16k_aligned"] else "MISALIGNED"
                zip_cell = f"`{lib['zip_data_offset_hex']}` ({mark})"
            else:
                zip_cell = "n/a"
            family = lib["runtime_family"] or "other"
            lines.append(
                f"| `{lib['entry_path']}` | `{lib['abi']}` | {family} | `{min_align}` | "
                f"{zip_cell} | **{str(lib['status']).upper()}** |"
            )

    memory = envelope["memory_budget"]
    assert isinstance(memory, dict)
    lines.append("")
    lines.append(f"## Memory Budget Estimate ({str(memory['status']).upper()})")
    lines.append("")
    lines.append(f"> {memory['estimation_disclaimer']}")
    lines.append("")
    breakdown = memory["breakdown_mb"]
    assert isinstance(breakdown, dict)
    if memory["status"] == "skipped":
        lines.append(f"- {memory['reason']}")
        lines.append(
            f"- Observed ELF 16 KB segment padding delta: `{breakdown['elf_16k_padding_mb']} MiB`"
        )
    else:
        lines.append(f"- **Estimated Peak RAM:** `{breakdown['estimated_peak_mb']} MiB`")
        lines.append(f"- **Usable App Budget:** `{breakdown['usable_budget_mb']} MiB`")
        lines.append(f"- **Utilization:** `{memory['utilization_pct']}%`")
        lines.append(f"- **KV-Cache:** `{breakdown['kv_cache_mb']} MiB`")
        lines.append(
            f"- **16 KB Page Padding (ELF + mmap):** `{breakdown['total_page_padding_mb']} MiB`"
        )
        if memory.get("reason"):
            lines.append(f"- **Finding:** {memory['reason']}")

    trace = envelope["trace_probe"]
    assert isinstance(trace, dict)
    lines.append("")
    lines.append(f"## Runtime Trace Probe ({str(trace['status']).upper()})")
    lines.append("")
    if trace["status"] == "skipped":
        lines.append(f"- {trace['reason']}")
    else:
        throughput = trace["throughput"]
        assert isinstance(throughput, dict)
        lines.append(f"- **Trace File:** `{trace['trace_path']}` ({trace['lines_scanned']} lines)")
        lines.append(
            f"- **Silent CPU Fallback:** `{trace['silent_cpu_fallback_detected']}`"
        )
        if throughput["prefill_tok_s"] is not None:
            lines.append(f"- **Prefill Speed:** `{throughput['prefill_tok_s']} tok/s`")
        if throughput["decode_tok_s"] is not None:
            lines.append(f"- **Decode Speed:** `{throughput['decode_tok_s']} tok/s`")
        findings = trace["findings"]
        assert isinstance(findings, list)
        if findings:
            lines.append("")
            for finding in findings:
                lines.append(
                    f"- Line {finding['line_number']} (`{finding['rule_id']}`): "
                    f"{finding['description']} — `{finding['excerpt']}`"
                )

    hints = envelope["remediation_hints"]
    assert isinstance(hints, list)
    if hints:
        lines.append("")
        lines.append("## Remediation Hints")
        lines.append("")
        for hint in hints:
            lines.append(f"- {hint}")

    return "\n".join(lines) + "\n"


def _render_terminal_summary(envelope: dict[str, object]) -> str:
    status = str(envelope["status"]).upper()
    if envelope.get("error"):
        return f"[{status}] droid-llm-16k: {envelope['error']}"

    archive = envelope["archive"]
    memory = envelope["memory_budget"]
    trace = envelope["trace_probe"]
    assert isinstance(archive, dict)
    assert isinstance(memory, dict)
    assert isinstance(trace, dict)

    lines = [
        f"[{status}] droid-llm-16k v{envelope['tool_version']} — {archive['artifact_path']}",
        f"  SHA-256 : {archive['sha256']}",
        (
            f"  Libs    : {archive['ai_runtime_so_count']} AI runtime / "
            f"{archive['total_so_count']} total .so "
            f"(AI failed: {archive['failed_ai_so_count']}, non-AI failed: {archive['failed_non_ai_so_count']})"
        ),
    ]

    for lib in archive["libraries"]:
        if lib["status"] == "fail":
            reasons = "; ".join(lib["failure_reasons"])
            tag = lib["runtime_family"] or "non-AI"
            lines.append(f"  FAIL    : {lib['entry_path']} [{tag}] -> {reasons}")

    if memory["status"] != "skipped":
        b = memory["breakdown_mb"]
        lines.append(
            f"  Memory  : {str(memory['status']).upper()} "
            f"(est {b['estimated_peak_mb']} MiB / budget {b['usable_budget_mb']} MiB, "
            f"{memory['utilization_pct']}%, static pre-flight estimate)"
        )
    else:
        lines.append("  Memory  : SKIPPED (--model-mb not provided)")

    if trace["status"] != "skipped":
        t = trace["throughput"]
        tps_parts = []
        if t["prefill_tok_s"] is not None:
            tps_parts.append(f"prefill={t['prefill_tok_s']} tok/s")
        if t["decode_tok_s"] is not None:
            tps_parts.append(f"decode={t['decode_tok_s']} tok/s")
        tps_suffix = f" ({', '.join(tps_parts)})" if tps_parts else ""
        lines.append(
            f"  Trace   : {str(trace['status']).upper()} "
            f"(fallback_markers={len(trace['findings'])}){tps_suffix}"
        )
    else:
        lines.append("  Trace   : SKIPPED (--trace not provided)")

    for hint in envelope["remediation_hints"]:
        lines.append(f"  Hint    : {hint}")

    return "\n".join(lines)


def _write_out_dir(out_dir: Path, envelope: dict[str, object]) -> None:
    """Create-only output directory writer (refuses existing directory/file)."""
    if out_dir.exists():
        raise FileExistsError(
            f"Output path '{out_dir}' already exists. --out is create-only to prevent overwriting."
        )
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "report.json").write_text(
        json.dumps(envelope, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(
        _render_markdown(envelope),
        encoding="utf-8",
    )


def _emit_unable(message: str, as_json: bool) -> int:
    envelope: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "tool": "droid-llm-16k",
        "tool_version": __version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "unable",
        "exit_code": EXIT_UNABLE,
        "error": message,
        "remediation_hints": [],
    }
    if as_json:
        print(json.dumps(envelope, indent=2))
    else:
        print(_render_terminal_summary(envelope), file=sys.stderr)
    return EXIT_UNABLE


def run_check(args: argparse.Namespace) -> int:
    """Execute the `check` subcommand and return deterministic exit code."""
    if args.out is not None and args.out.exists():
        return _emit_unable(
            f"Output path '{args.out}' already exists. --out is create-only to prevent overwriting.",
            args.json,
        )

    try:
        archive = inspect_archive(Path(args.artifact))
        memory = estimate_memory_budget(
            model_mb=args.model_mb,
            elf_16k_padding_delta_bytes=archive.total_elf_16k_padding_delta_bytes,
            context_len=args.context_len,
            device_ram_gb=args.device_ram_gb,
            usable_ram_ratio=args.usable_ram_ratio,
            kv_quant=args.kv_quant,
            layers=args.layers,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            runtime_overhead_mb=args.runtime_overhead_mb,
        )
        trace = probe_trace_file(args.trace)
    except (ArchiveInspectionError, MemoryBudgetConfigError, TraceProbeError) as exc:
        return _emit_unable(str(exc), args.json)

    if args.require_ai_runtime and archive.ai_runtime_so_count == 0:
        return _emit_unable(
            (
                f"No recognized AI runtime .so libraries found in '{args.artifact}' "
                "(--require-ai-runtime is set)."
            ),
            args.json,
        )

    lib_failed = archive.failed_ai_so_count > 0 or (
        args.include_non_ai and archive.failed_non_ai_so_count > 0
    )
    memory_failed = memory.status == "fail"
    trace_failed = trace.status == "fail"

    failed = lib_failed or memory_failed or trace_failed
    status = "fail" if failed else "pass"
    exit_code = EXIT_FAIL if failed else EXIT_PASS

    remediation_hints = _collect_remediation_hints(
        archive, memory, trace, args.include_non_ai
    )

    envelope: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "tool": "droid-llm-16k",
        "tool_version": __version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "exit_code": exit_code,
        "checks": {
            "elf_zip_16k": "fail" if lib_failed else "pass",
            "memory_budget": memory.status,
            "trace_probe": trace.status,
        },
        "archive": archive.to_dict(),
        "memory_budget": memory.to_dict(),
        "trace_probe": trace.to_dict(),
        "remediation_hints": remediation_hints,
    }

    if args.out is not None:
        try:
            _write_out_dir(args.out, envelope)
        except OSError as exc:
            return _emit_unable(f"Failed to write output directory: {exc}", args.json)

    if args.json:
        print(json.dumps(envelope, indent=2))
    else:
        print(_render_terminal_summary(envelope))

    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "check":
        return run_check(args)
    parser.print_help(sys.stderr)
    return EXIT_UNABLE


if __name__ == "__main__":
    raise SystemExit(main())
