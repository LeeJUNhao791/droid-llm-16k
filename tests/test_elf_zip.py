"""Unit tests for pure-Python ELF64 PT_LOAD & ZIP 16 KB alignment inspection."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from droid_llm_16k.elf_zip import (
    ArchiveInspectionError,
    classify_ai_runtime,
    inspect_archive,
    parse_elf_bytes,
)
from tests.fixtures import (
    build_synthetic_elf32,
    build_synthetic_elf64,
    write_synthetic_archive,
)


class TestElfZipInspection(unittest.TestCase):
    def test_classify_ai_runtimes(self) -> None:
        cases = {
            "libllama.so": "llama.cpp/ggml",
            "libggml-cpu.so": "llama.cpp/ggml",
            "liblitert_jni.so": "LiteRT/TFLite",
            "libtensorflowlite_gpu_delegate.so": "LiteRT/TFLite",
            "libonnxruntime.so": "ONNX Runtime",
            "libQnnHtp.so": "Qualcomm QNN",
            "libmediapipe_tasks_genai_jni.so": "MediaPipe",
            "libwhisper.so": "whisper.cpp",
            "libdjl_tokenizer.so": "DJL tokenizer",
            "libcustom_ui.so": None,
        }
        for filename, expected in cases.items():
            self.assertEqual(classify_ai_runtime(filename), expected, filename)

    def test_parse_elf64_16k_pass_and_4k_fail(self) -> None:
        elf_16k = parse_elf_bytes(build_synthetic_elf64(p_align=0x4000))
        self.assertTrue(elf_16k.valid_elf)
        self.assertEqual(elf_16k.elf_class, "ELF64")
        self.assertEqual(elf_16k.machine, "arm64-v8a")
        self.assertEqual(elf_16k.min_p_align, 0x4000)
        self.assertTrue(elf_16k.elf_16k_aligned)

        elf_4k = parse_elf_bytes(build_synthetic_elf64(p_align=0x1000))
        self.assertTrue(elf_4k.valid_elf)
        self.assertEqual(elf_4k.min_p_align, 0x1000)
        self.assertFalse(elf_4k.elf_16k_aligned)

        # Second PT_LOAD misaligned must fail even if first is 16 KB aligned.
        elf_mixed = parse_elf_bytes(
            build_synthetic_elf64(p_align=0x4000, extra_load_align=0x1000)
        )
        self.assertEqual(elf_mixed.min_p_align, 0x1000)
        self.assertFalse(elf_mixed.elf_16k_aligned)

    def test_parse_elf32_informational(self) -> None:
        elf32 = parse_elf_bytes(build_synthetic_elf32())
        self.assertTrue(elf32.valid_elf)
        self.assertEqual(elf32.elf_class, "ELF32")
        self.assertIsNone(elf32.elf_16k_aligned)

    def test_inspect_apk_aligned_and_misaligned_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            apk_pass = write_synthetic_archive(
                root / "aligned.apk",
                [
                    ("lib/arm64-v8a/libllama.so", build_synthetic_elf64(p_align=0x4000), False, True),
                    ("lib/x86_64/libggml.so", build_synthetic_elf64(p_align=0x4000, e_machine=62), False, True),
                    ("lib/armeabi-v7a/libllama.so", build_synthetic_elf32(), False, False),
                ],
            )
            rep_pass = inspect_archive(apk_pass)
            self.assertEqual(rep_pass.artifact_type, "apk")
            self.assertEqual(rep_pass.ai_runtime_so_count, 3)
            self.assertEqual(rep_pass.failed_ai_so_count, 0)
            self.assertEqual(len(rep_pass.sha256), 64)

            apk_misaligned = write_synthetic_archive(
                root / "misaligned.apk",
                [
                    ("lib/arm64-v8a/libllama.so", build_synthetic_elf64(p_align=0x4000), False, False),
                ],
            )
            rep_fail = inspect_archive(apk_misaligned)
            self.assertEqual(rep_fail.failed_ai_so_count, 1)
            self.assertFalse(rep_fail.libraries[0].zip_16k_aligned)
            self.assertEqual(rep_fail.libraries[0].status, "fail")

    def test_inspect_aar_enforces_elf_but_not_zip_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            aar_ok = write_synthetic_archive(
                root / "sdk.aar",
                [
                    ("jni/arm64-v8a/libQnnHtp.so", build_synthetic_elf64(p_align=0x4000), False, False),
                ],
            )
            rep_ok = inspect_archive(aar_ok)
            self.assertEqual(rep_ok.artifact_type, "aar")
            self.assertEqual(rep_ok.failed_ai_so_count, 0)

            aar_bad_elf = write_synthetic_archive(
                root / "sdk-4k.aar",
                [
                    ("jni/arm64-v8a/libQnnHtp.so", build_synthetic_elf64(p_align=0x1000), False, False),
                ],
            )
            rep_bad = inspect_archive(aar_bad_elf)
            self.assertEqual(rep_bad.failed_ai_so_count, 1)

    def test_corrupted_archive_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "corrupt.apk"
            bad.write_bytes(b"not-a-zip-archive")
            with self.assertRaises(ArchiveInspectionError):
                inspect_archive(bad)


if __name__ == "__main__":
    unittest.main()
