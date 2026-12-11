"""Unit tests for offline ADB/delegate trace silent CPU-fallback prober."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from droid_llm_16k.trace_probe import (
    TraceProbeError,
    parse_trace_text,
    probe_trace_file,
)


class TestTraceProbe(unittest.TestCase):
    def test_clean_npu_trace_passes_and_extracts_throughput(self) -> None:
        trace = "\n".join([
            "I/LiteRT: Initialized QNN HTP delegate successfully on Snapdragon 8 Gen 3",
            "I/LLM: prefill: 312.4 tok/s",
            "I/LLM: decode: 28.7 tok/s",
        ])
        report = parse_trace_text(trace)
        self.assertEqual(report.status, "pass")
        self.assertFalse(report.silent_cpu_fallback_detected)
        self.assertEqual(len(report.findings), 0)
        self.assertAlmostEqual(report.prefill_tok_s or 0.0, 312.4)
        self.assertAlmostEqual(report.decode_tok_s or 0.0, 28.7)

    def test_detects_qnn_and_generic_cpu_fallback(self) -> None:
        trace = "\n".join([
            "W/QnnDelegate: QNN delegate failed with error 1002",
            "W/LiteRT: Falling back to CPU execution",
            "I/llama: prompt eval time = 812.0 ms / 100 tokens ( 123.15 tokens per second)",
            "I/llama: eval time = 4000.0 ms / 20 runs ( 5.00 tokens per second)",
        ])
        report = parse_trace_text(trace)
        self.assertEqual(report.status, "fail")
        self.assertTrue(report.silent_cpu_fallback_detected)
        rule_ids = {f.rule_id for f in report.findings}
        self.assertIn("qnn-delegate-failed", rule_ids)
        self.assertIn("cpu-fallback-generic", rule_ids)
        self.assertAlmostEqual(report.prefill_tok_s or 0.0, 123.15)
        self.assertAlmostEqual(report.decode_tok_s or 0.0, 5.0)

    def test_detects_contextual_ggml_cpu_fallback(self) -> None:
        trace = "\n".join([
            "E/llama: Vulkan backend failed to initialize device 0",
            "I/llama: using ggml_backend_cpu with 4 threads",
        ])
        report = parse_trace_text(trace)
        self.assertEqual(report.status, "fail")
        self.assertEqual(report.findings[0].rule_id, "ggml-cpu-fallback-contextual")

    def test_missing_trace_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does-not-exist.log"
            with self.assertRaises(TraceProbeError):
                probe_trace_file(missing)


if __name__ == "__main__":
    unittest.main()
