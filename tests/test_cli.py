"""End-to-end CLI contract tests (3-state exit codes, --json, --out create-only guard)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from droid_llm_16k import __version__
from droid_llm_16k.cli import EXIT_FAIL, EXIT_PASS, EXIT_UNABLE, main
from tests.fixtures import build_synthetic_elf64, write_synthetic_archive


class TestCliContract(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_version_flag(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            with self.assertRaises(SystemExit) as ctx:
                main(["--version"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertEqual(__version__, "0.1.0")
        self.assertEqual(stdout.getvalue().strip(), "droid-llm-16k 0.1.0")

    def test_pass_with_json_and_out_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            apk = write_synthetic_archive(
                root / "pass.apk",
                [
                    ("lib/arm64-v8a/libllama.so", build_synthetic_elf64(p_align=0x4000), False, True),
                    ("lib/arm64-v8a/libggml.so", build_synthetic_elf64(p_align=0x4000), False, True),
                ],
            )
            trace = root / "clean.log"
            trace.write_text("I/LLM: QNN HTP active\nI/LLM: decode: 26.4 tok/s\n", encoding="utf-8")
            out_dir = root / "report_out"

            code, out, _err = self._run_cli([
                "check",
                str(apk),
                "--model-mb", "1800",
                "--device-ram-gb", "8",
                "--context-len", "4096",
                "--kv-quant", "q8_0",
                "--trace", str(trace),
                "--require-ai-runtime",
                "--json",
                "--out", str(out_dir),
            ])
            self.assertEqual(code, EXIT_PASS)
            payload = json.loads(out)
            self.assertEqual(payload["status"], "pass")
            self.assertEqual(payload["exit_code"], 0)
            self.assertEqual(payload["archive"]["ai_runtime_so_count"], 2)
            self.assertEqual(payload["memory_budget"]["status"], "pass")
            self.assertEqual(payload["trace_probe"]["status"], "pass")
            self.assertTrue((out_dir / "report.json").is_file())
            self.assertTrue((out_dir / "report.md").is_file())

    def test_out_dir_create_only_refuses_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            apk = write_synthetic_archive(
                root / "pass.apk",
                [("lib/arm64-v8a/libllama.so", build_synthetic_elf64(p_align=0x4000), False, True)],
            )
            existing = root / "already_exists"
            existing.mkdir()

            code, out, _err = self._run_cli([
                "check",
                str(apk),
                "--json",
                "--out", str(existing),
            ])
            self.assertEqual(code, EXIT_UNABLE)
            payload = json.loads(out)
            self.assertEqual(payload["status"], "unable")
            self.assertIn("already exists", payload["error"])

    def test_fail_on_4k_elf_oom_and_cpu_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            apk = write_synthetic_archive(
                root / "fail.apk",
                [("lib/arm64-v8a/libonnxruntime.so", build_synthetic_elf64(p_align=0x1000), False, False)],
            )
            trace = root / "fallback.log"
            trace.write_text("W/ORT: NNAPI delegate failed; Falling back to CPU\n", encoding="utf-8")

            code, out, _err = self._run_cli([
                "check",
                str(apk),
                "--model-mb", "3500",
                "--device-ram-gb", "6",
                "--trace", str(trace),
                "--json",
            ])
            self.assertEqual(code, EXIT_FAIL)
            payload = json.loads(out)
            self.assertEqual(payload["status"], "fail")
            self.assertEqual(payload["checks"]["elf_zip_16k"], "fail")
            self.assertEqual(payload["checks"]["memory_budget"], "fail")
            self.assertEqual(payload["checks"]["trace_probe"], "fail")
            self.assertGreaterEqual(len(payload["remediation_hints"]), 3)

    def test_unable_when_require_ai_runtime_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            apk = write_synthetic_archive(
                root / "no_ai.apk",
                [("lib/arm64-v8a/libmy_game_audio.so", build_synthetic_elf64(p_align=0x4000), False, True)],
            )
            code, out, _err = self._run_cli([
                "check",
                str(apk),
                "--require-ai-runtime",
                "--json",
            ])
            self.assertEqual(code, EXIT_UNABLE)
            payload = json.loads(out)
            self.assertEqual(payload["status"], "unable")
            self.assertIn("No recognized AI runtime", payload["error"])

    def test_unable_on_corrupted_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corrupt = Path(tmp) / "broken.apk"
            corrupt.write_bytes(b"corrupt")
            code, out, _err = self._run_cli(["check", str(corrupt), "--json"])
            self.assertEqual(code, EXIT_UNABLE)
            payload = json.loads(out)
            self.assertEqual(payload["status"], "unable")


if __name__ == "__main__":
    unittest.main()
