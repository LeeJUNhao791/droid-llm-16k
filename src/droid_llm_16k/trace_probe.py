"""Offline parser for ADB logcat / delegate runtime traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re


class TraceProbeError(Exception):
    """Raised when a supplied runtime trace file cannot be read."""


@dataclass(frozen=True)
class FallbackFinding:
    """Single detected silent CPU fallback marker in a runtime trace."""

    line_number: int
    rule_id: str
    description: str
    excerpt: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TraceProbeReport:
    """Structured result of offline ADB/delegate trace probing."""

    status: str  # "pass" | "fail" | "skipped"
    trace_path: str | None
    lines_scanned: int
    silent_cpu_fallback_detected: bool
    findings: tuple[FallbackFinding, ...]
    prefill_tok_s: float | None
    decode_tok_s: float | None
    reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "trace_path": self.trace_path,
            "lines_scanned": self.lines_scanned,
            "silent_cpu_fallback_detected": self.silent_cpu_fallback_detected,
            "findings": [f.to_dict() for f in self.findings],
            "throughput": {
                "prefill_tok_s": self.prefill_tok_s,
                "decode_tok_s": self.decode_tok_s,
            },
            "reason": self.reason,
        }


DIRECT_FALLBACK_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "cpu-fallback-generic",
        "Explicit fallback to CPU execution detected.",
        re.compile(r"\bfall(?:ing)?\s+back\s+to\s+(?:default\s+)?cpu\b", re.IGNORECASE),
    ),
    (
        "qnn-delegate-failed",
        "Qualcomm QNN / HTP delegate initialization or execution failed.",
        re.compile(
            r"(?:\bqnn\s+delegate\s+failed\b|\bqnndelegate\b.*\bfailed\b|"
            r"\bfailed\s+to\s+(?:init(?:ialize)?|load|create)\s+qnn\b|"
            r"\bhtp\b.*\bfall(?:ing)?\s+back\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "nnapi-delegate-failed",
        "Android NNAPI delegate failed or fell back to CPU.",
        re.compile(
            r"(?:\bnnapi\s+delegate\s+failed\b|\bnnapidelegate\b.*\bfailed\b|"
            r"\bnnapi\b.*\bfall(?:ing)?\s+back\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "gpu-delegate-failed",
        "GPU / OpenCL / Vulkan delegate failed.",
        re.compile(
            r"(?:\bgpu\s*delegate\s+failed\b|\bgpudelegate\b.*\bfailed\b|"
            r"\b(?:opencl|vulkan)\b.*\bfailed\b.*\bcpu\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "ggml-cpu-fallback-inline",
        "ggml backend fell back to CPU after accelerator request.",
        re.compile(
            r"(?:\bggml_backend_cpu\b.*\bfallback\b|"
            r"\b(?:vulkan|opencl|qnn|hexagon|gpu|npu)\b.*\b(?:failed|unavailable|disabled)\b.*\bggml_backend_cpu\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "xnnpack-delegate-fallback",
        "Accelerator delegate failed and fell back to XNNPACK CPU delegate.",
        re.compile(
            r"\bdelegate\b.*\bfailed\b.*\bxnnpack\b",
            re.IGNORECASE,
        ),
    ),
)

ACCEL_FAILURE_PATTERN = re.compile(
    r"\b(?:qnn|hexagon|htp|vulkan|opencl|gpu|npu|nnapi)\b.*\b(?:failed|unavailable|error|unsupported|not\s+found)\b",
    re.IGNORECASE,
)
GGML_CPU_PATTERN = re.compile(r"\bggml_backend_cpu\b", re.IGNORECASE)

PREFILL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bprefill(?:[_\s-]*speed|[_\s-]*tps)?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:tok(?:ens?)?(?:/s|\s+per\s+second)|t/s)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"prompt\s+eval\s+time\s*=.*?\(\s*([0-9]+(?:\.[0-9]+)?)\s*tokens\s+per\s+second\)",
        re.IGNORECASE,
    ),
)

DECODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bdecode(?:[_\s-]*speed|[_\s-]*tps)?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:tok(?:ens?)?(?:/s|\s+per\s+second)|t/s)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!prompt\s)\beval\s+time\s*=.*?\(\s*([0-9]+(?:\.[0-9]+)?)\s*tokens\s+per\s+second\)",
        re.IGNORECASE,
    ),
)


def parse_trace_text(text: str, trace_path: str | None = None) -> TraceProbeReport:
    """Analyze runtime trace text for silent CPU fallback and tok/s metrics."""
    lines = text.splitlines()
    findings: list[FallbackFinding] = []
    seen_lines: set[tuple[int, str]] = set()

    accel_failed_line: int | None = None
    ggml_cpu_line: tuple[int, str] | None = None
    prefill_tok_s: float | None = None
    decode_tok_s: float | None = None

    for idx, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue

        for rule_id, description, pattern in DIRECT_FALLBACK_RULES:
            if pattern.search(line):
                key = (idx, rule_id)
                if key not in seen_lines:
                    seen_lines.add(key)
                    findings.append(
                        FallbackFinding(
                            line_number=idx,
                            rule_id=rule_id,
                            description=description,
                            excerpt=line[:200],
                        )
                    )

        if accel_failed_line is None and ACCEL_FAILURE_PATTERN.search(line):
            accel_failed_line = idx
        if ggml_cpu_line is None and GGML_CPU_PATTERN.search(line):
            ggml_cpu_line = (idx, line[:200])

        for pattern in PREFILL_PATTERNS:
            match = pattern.search(line)
            if match:
                prefill_tok_s = float(match.group(1))
                break

        for pattern in DECODE_PATTERNS:
            match = pattern.search(line)
            if match:
                decode_tok_s = float(match.group(1))
                break

    if (
        accel_failed_line is not None
        and ggml_cpu_line is not None
        and not any(f.rule_id.startswith("ggml-cpu") for f in findings)
    ):
        line_no, excerpt = ggml_cpu_line
        findings.append(
            FallbackFinding(
                line_number=line_no,
                rule_id="ggml-cpu-fallback-contextual",
                description=(
                    f"ggml_backend_cpu active after accelerator error on line {accel_failed_line}."
                ),
                excerpt=excerpt,
            )
        )

    detected = len(findings) > 0
    return TraceProbeReport(
        status="fail" if detected else "pass",
        trace_path=trace_path,
        lines_scanned=len(lines),
        silent_cpu_fallback_detected=detected,
        findings=tuple(findings),
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
        reason=(
            f"Detected {len(findings)} silent CPU fallback marker(s) in runtime trace."
            if detected
            else None
        ),
    )


def probe_trace_file(trace_path: Path | None) -> TraceProbeReport:
    """Read and analyze an optional ADB logcat / delegate trace text file."""
    if trace_path is None:
        return TraceProbeReport(
            status="skipped",
            trace_path=None,
            lines_scanned=0,
            silent_cpu_fallback_detected=False,
            findings=(),
            prefill_tok_s=None,
            decode_tok_s=None,
            reason="Skipped delegate trace probe because --trace was not provided.",
        )

    if not trace_path.exists():
        raise TraceProbeError(f"Trace file does not exist: '{trace_path}'.")
    if not trace_path.is_file():
        raise TraceProbeError(f"Trace path is not a regular file: '{trace_path}'.")

    try:
        text = trace_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise TraceProbeError(f"Unable to read trace file '{trace_path}': {exc}") from exc

    return parse_trace_text(text, trace_path=str(trace_path))
