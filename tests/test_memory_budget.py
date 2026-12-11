"""Unit tests for deterministic 16 KB page-padding & KV-cache RAM estimator."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from droid_llm_16k.memory_budget import (
    MemoryBudgetConfigError,
    estimate_memory_budget,
)


class TestMemoryBudget(unittest.TestCase):
    def test_skipped_when_model_mb_missing(self) -> None:
        report = estimate_memory_budget(model_mb=None, elf_16k_padding_delta_bytes=65536)
        self.assertEqual(report.status, "skipped")
        self.assertIsNone(report.estimated_peak_mb)
        self.assertAlmostEqual(report.elf_16k_padding_mb, 65536 / (1024 * 1024), places=6)
        self.assertIn("not a physical-device", report.estimation_disclaimer.lower())

    def test_pass_within_8gb_budget(self) -> None:
        # 8 GiB * 0.45 = 3686.4 MiB usable budget.
        # 32 layers * 8 kv_heads * 128 head_dim * 4096 ctx * 2 (K+V) * 2 B (fp16) = 512 MiB KV cache.
        report = estimate_memory_budget(
            model_mb=1800.0,
            context_len=4096,
            device_ram_gb=8.0,
            kv_quant="fp16",
            layers=32,
            kv_heads=8,
            head_dim=128,
        )
        self.assertEqual(report.status, "pass")
        self.assertAlmostEqual(report.kv_cache_mb, 512.0, places=4)
        self.assertIsNotNone(report.estimated_peak_mb)
        assert report.estimated_peak_mb is not None
        self.assertLess(report.estimated_peak_mb, report.usable_budget_mb)

    def test_fail_oom_on_6gb_device_with_long_context(self) -> None:
        # 6 GiB * 0.45 = 2764.8 MiB usable budget; 2400 MiB model + 1024 MiB KV exceeds budget.
        report = estimate_memory_budget(
            model_mb=2400.0,
            context_len=8192,
            device_ram_gb=6.0,
            kv_quant="fp16",
        )
        self.assertEqual(report.status, "fail")
        self.assertIn("exceeds usable app budget", report.reason or "")

    def test_kv_quant_reduces_kv_cache(self) -> None:
        fp16 = estimate_memory_budget(model_mb=1800.0, kv_quant="fp16")
        q8 = estimate_memory_budget(model_mb=1800.0, kv_quant="q8_0")
        q4 = estimate_memory_budget(model_mb=1800.0, kv_quant="q4_0")
        self.assertGreater(fp16.kv_cache_mb, q8.kv_cache_mb)
        self.assertGreater(q8.kv_cache_mb, q4.kv_cache_mb)

    def test_invalid_parameters_raise(self) -> None:
        with self.assertRaises(MemoryBudgetConfigError):
            estimate_memory_budget(model_mb=-10.0)
        with self.assertRaises(MemoryBudgetConfigError):
            estimate_memory_budget(model_mb=1000.0, kv_quant="int2")
        with self.assertRaises(MemoryBudgetConfigError):
            estimate_memory_budget(model_mb=1000.0, usable_ram_ratio=1.5)


if __name__ == "__main__":
    unittest.main()
