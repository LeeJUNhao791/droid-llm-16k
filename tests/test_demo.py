"""Tests for the self-contained examples/run_demo.py script."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SCRIPT = REPO_ROOT / "examples" / "run_demo.py"


class DemoScriptTests(unittest.TestCase):
    def test_demo_script_runs_cleanly_and_verifies_fail_then_pass(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", str(DEMO_SCRIPT)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("[FAIL] droid-llm-16k", proc.stdout)
        self.assertIn("lib/arm64-v8a/libggml-cpu.so", proc.stdout)
        self.assertIn("-> Exit code: 1 (expected 1 = FAIL)", proc.stdout)
        self.assertIn("[PASS] droid-llm-16k", proc.stdout)
        self.assertIn("demo-good-16k.apk", proc.stdout)
        self.assertIn("-> Exit code: 0 (expected 0 = PASS)", proc.stdout)
        self.assertIn("Summary: BEFORE exit=1 (FAIL)  ->  AFTER exit=0 (PASS)", proc.stdout)


if __name__ == "__main__":
    unittest.main()
