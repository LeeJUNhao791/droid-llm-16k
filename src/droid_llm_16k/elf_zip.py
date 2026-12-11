"""Pure-Python ELF64 PT_LOAD alignment & Android ZIP 16 KB offset inspector."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import re
import struct
import zipfile

PAGE_SIZE_4K = 4096
PAGE_SIZE_16K = 16384

ELF_MAGIC = b"\x7fELF"
ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2
PT_LOAD = 1

MACHINE_NAMES: dict[int, str] = {
    3: "x86",
    40: "arm",
    62: "x86_64",
    183: "arm64-v8a",
    243: "riscv64",
}

ABI_64BIT = frozenset({"arm64-v8a", "x86_64", "riscv64"})
KNOWN_ABIS = frozenset({"arm64-v8a", "x86_64", "riscv64", "armeabi-v7a", "x86"})

AI_RUNTIME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "llama.cpp/ggml",
        re.compile(r"^lib(llama|ggml|mtmd)[a-z0-9._-]*\.so$", re.IGNORECASE),
    ),
    (
        "LiteRT/TFLite",
        re.compile(
            r"^lib(litert|tensorflowlite|tflite|ai_edge)[a-z0-9._-]*\.so$",
            re.IGNORECASE,
        ),
    ),
    (
        "ONNX Runtime",
        re.compile(r"^lib(onnxruntime|ort)[a-z0-9._-]*\.so$", re.IGNORECASE),
    ),
    (
        "Qualcomm QNN",
        re.compile(r"^lib(qnn|htp|snpe)[a-z0-9._-]*\.so$", re.IGNORECASE),
    ),
    (
        "MediaPipe",
        re.compile(
            r"^lib(mediapipe|llm_inference_engine|tasks_genai)[a-z0-9._-]*\.so$",
            re.IGNORECASE,
        ),
    ),
    (
        "whisper.cpp",
        re.compile(r"^libwhisper[a-z0-9._-]*\.so$", re.IGNORECASE),
    ),
    (
        "DJL tokenizer",
        re.compile(r"^lib(djl_tokenizer|tokenizers)[a-z0-9._-]*\.so$", re.IGNORECASE),
    ),
)


class ArchiveInspectionError(Exception):
    """Raised when the input archive is missing, unreadable, or corrupted."""


@dataclass(frozen=True)
class LoadSegment:
    """Single ELF PT_LOAD program header summary."""

    p_offset: int
    p_vaddr: int
    p_filesz: int
    p_memsz: int
    p_align: int
    align_16k_ok: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ElfInspection:
    """Parsed ELF metadata for a single shared library."""

    valid_elf: bool
    elf_class: str
    machine: str
    load_segments: tuple[LoadSegment, ...]
    min_p_align: int | None
    elf_16k_aligned: bool | None
    padding_delta_bytes: int
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "valid_elf": self.valid_elf,
            "elf_class": self.elf_class,
            "machine": self.machine,
            "load_segments": [seg.to_dict() for seg in self.load_segments],
            "min_p_align": self.min_p_align,
            "min_p_align_hex": (
                hex(self.min_p_align) if self.min_p_align is not None else None
            ),
            "elf_16k_aligned": self.elf_16k_aligned,
            "padding_delta_bytes": self.padding_delta_bytes,
            "error": self.error,
        }


@dataclass(frozen=True)
class NativeLibraryReport:
    """Combined ELF + ZIP + AI runtime classification report for one .so entry."""

    entry_path: str
    filename: str
    abi: str
    is_64bit_abi: bool
    runtime_family: str | None
    is_ai_runtime: bool
    compressed: bool
    zip_data_offset: int | None
    zip_16k_aligned: bool | None
    zip_check_enforced: bool
    elf: ElfInspection
    status: str  # "pass" | "fail" | "info"
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "entry_path": self.entry_path,
            "filename": self.filename,
            "abi": self.abi,
            "is_64bit_abi": self.is_64bit_abi,
            "runtime_family": self.runtime_family,
            "is_ai_runtime": self.is_ai_runtime,
            "compressed": self.compressed,
            "zip_data_offset": self.zip_data_offset,
            "zip_data_offset_hex": (
                hex(self.zip_data_offset) if self.zip_data_offset is not None else None
            ),
            "zip_16k_aligned": self.zip_16k_aligned,
            "zip_check_enforced": self.zip_check_enforced,
            "elf": self.elf.to_dict(),
            "status": self.status,
            "failure_reasons": list(self.failure_reasons),
        }


@dataclass(frozen=True)
class ArchiveReport:
    """Aggregate inspection report for an APK, AAB, or AAR archive."""

    artifact_path: str
    artifact_type: str
    sha256: str
    size_bytes: int
    total_so_count: int
    ai_runtime_so_count: int
    failed_ai_so_count: int
    failed_non_ai_so_count: int
    total_elf_16k_padding_delta_bytes: int
    libraries: tuple[NativeLibraryReport, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_path": self.artifact_path,
            "artifact_type": self.artifact_type,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "total_so_count": self.total_so_count,
            "ai_runtime_so_count": self.ai_runtime_so_count,
            "failed_ai_so_count": self.failed_ai_so_count,
            "failed_non_ai_so_count": self.failed_non_ai_so_count,
            "total_elf_16k_padding_delta_bytes": self.total_elf_16k_padding_delta_bytes,
            "libraries": [lib.to_dict() for lib in self.libraries],
        }


def align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to the next multiple of ``alignment``."""
    if value <= 0 or alignment <= 0:
        return 0
    return ((value + alignment - 1) // alignment) * alignment


def classify_ai_runtime(filename: str) -> str | None:
    """Classify a shared library filename into an AI runtime family, or None."""
    base = Path(filename).name
    for family, pattern in AI_RUNTIME_PATTERNS:
        if pattern.match(base):
            return family
    return None


def detect_abi_from_entry(entry_path: str) -> str:
    """Extract Android ABI directory from a ZIP entry path, or 'unknown'."""
    parts = entry_path.replace("\\", "/").split("/")
    for part in parts[:-1]:
        if part in KNOWN_ABIS:
            return part
    return "unknown"


def detect_artifact_type(path: Path) -> str:
    """Return normalized artifact type based on file extension."""
    suffix = path.suffix.lower().lstrip(".")
    if suffix in {"apk", "aab", "aar"}:
        return suffix
    return "zip"


def compute_sha256(path: Path) -> tuple[str, int]:
    """Compute SHA-256 hex digest and file size in bytes."""
    hasher = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(65536)
                if not chunk:
                    break
                size += len(chunk)
                hasher.update(chunk)
    except OSError as exc:
        raise ArchiveInspectionError(f"Unable to read artifact '{path}': {exc}") from exc
    return hasher.hexdigest(), size


def parse_elf_bytes(data: bytes) -> ElfInspection:
    """Parse an ELF binary in pure Python and inspect PT_LOAD p_align values."""
    if len(data) < 16 or data[:4] != ELF_MAGIC:
        return ElfInspection(
            valid_elf=False,
            elf_class="invalid",
            machine="unknown",
            load_segments=(),
            min_p_align=None,
            elf_16k_aligned=None,
            padding_delta_bytes=0,
            error="Not a valid ELF binary (missing 0x7fELF header).",
        )

    ei_class = data[4]
    ei_data = data[5]
    if ei_data == ELFDATA2LSB:
        endian = "<"
    elif ei_data == ELFDATA2MSB:
        endian = ">"
    else:
        return ElfInspection(
            valid_elf=False,
            elf_class="unknown",
            machine="unknown",
            load_segments=(),
            min_p_align=None,
            elf_16k_aligned=None,
            padding_delta_bytes=0,
            error=f"Unsupported ELF endianness marker: {ei_data}.",
        )

    if ei_class == ELFCLASS32:
        if len(data) < 52:
            return ElfInspection(
                valid_elf=False,
                elf_class="ELF32",
                machine="unknown",
                load_segments=(),
                min_p_align=None,
                elf_16k_aligned=None,
                padding_delta_bytes=0,
                error="Truncated ELF32 header.",
            )
        e_machine = struct.unpack_from(f"{endian}H", data, 18)[0]
        return ElfInspection(
            valid_elf=True,
            elf_class="ELF32",
            machine=MACHINE_NAMES.get(e_machine, f"machine_{e_machine}"),
            load_segments=(),
            min_p_align=None,
            elf_16k_aligned=None,
            padding_delta_bytes=0,
            error=None,
        )

    if ei_class != ELFCLASS64:
        return ElfInspection(
            valid_elf=False,
            elf_class=f"class_{ei_class}",
            machine="unknown",
            load_segments=(),
            min_p_align=None,
            elf_16k_aligned=None,
            padding_delta_bytes=0,
            error=f"Unsupported ELF class: {ei_class}.",
        )

    if len(data) < 64:
        return ElfInspection(
            valid_elf=False,
            elf_class="ELF64",
            machine="unknown",
            load_segments=(),
            min_p_align=None,
            elf_16k_aligned=None,
            padding_delta_bytes=0,
            error="Truncated ELF64 header.",
        )

    e_machine = struct.unpack_from(f"{endian}H", data, 18)[0]
    e_phoff = struct.unpack_from(f"{endian}Q", data, 32)[0]
    e_phentsize = struct.unpack_from(f"{endian}H", data, 54)[0]
    e_phnum = struct.unpack_from(f"{endian}H", data, 56)[0]
    machine = MACHINE_NAMES.get(e_machine, f"machine_{e_machine}")

    if e_phnum == 0 or e_phentsize < 56:
        return ElfInspection(
            valid_elf=False,
            elf_class="ELF64",
            machine=machine,
            load_segments=(),
            min_p_align=None,
            elf_16k_aligned=None,
            padding_delta_bytes=0,
            error="ELF64 binary has no valid program header table.",
        )

    table_end = e_phoff + (e_phnum * e_phentsize)
    if table_end > len(data):
        return ElfInspection(
            valid_elf=False,
            elf_class="ELF64",
            machine=machine,
            load_segments=(),
            min_p_align=None,
            elf_16k_aligned=None,
            padding_delta_bytes=0,
            error="ELF64 program header table extends past end of file.",
        )

    segments: list[LoadSegment] = []
    padding_delta = 0

    for idx in range(e_phnum):
        offset = e_phoff + idx * e_phentsize
        p_type, _p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_align = (
            struct.unpack_from(f"{endian}IIQQQQQQ", data, offset)
        )
        if p_type != PT_LOAD:
            continue
        align_ok = (
            p_align >= PAGE_SIZE_16K
            and (p_align % PAGE_SIZE_16K == 0)
            and ((p_offset % PAGE_SIZE_16K) == (p_vaddr % PAGE_SIZE_16K))
        )
        segments.append(
            LoadSegment(
                p_offset=p_offset,
                p_vaddr=p_vaddr,
                p_filesz=p_filesz,
                p_memsz=p_memsz,
                p_align=p_align,
                align_16k_ok=align_ok,
            )
        )
        padding_delta += align_up(p_memsz, PAGE_SIZE_16K) - align_up(
            p_memsz, PAGE_SIZE_4K
        )

    if not segments:
        return ElfInspection(
            valid_elf=False,
            elf_class="ELF64",
            machine=machine,
            load_segments=(),
            min_p_align=None,
            elf_16k_aligned=None,
            padding_delta_bytes=0,
            error="ELF64 binary contains zero PT_LOAD segments.",
        )

    min_align = min(seg.p_align for seg in segments)
    all_aligned = all(seg.align_16k_ok for seg in segments)
    return ElfInspection(
        valid_elf=True,
        elf_class="ELF64",
        machine=machine,
        load_segments=tuple(segments),
        min_p_align=min_align,
        elf_16k_aligned=all_aligned,
        padding_delta_bytes=padding_delta,
        error=None,
    )


def _read_zip_data_offset(raw_file, info: zipfile.ZipInfo) -> int:
    """Compute exact byte offset of entry payload from ZIP Local File Header."""
    raw_file.seek(info.header_offset)
    lfh = raw_file.read(30)
    if len(lfh) < 30 or lfh[:4] != b"PK\x03\x04":
        raise ArchiveInspectionError(
            f"Corrupted ZIP Local File Header for entry '{info.filename}'."
        )
    fname_len, extra_len = struct.unpack_from("<HH", lfh, 26)
    return info.header_offset + 30 + fname_len + extra_len


def inspect_archive(artifact_path: Path) -> ArchiveReport:
    """Inspect an APK, AAB, or AAR archive for 16 KB ELF + ZIP alignment."""
    if not artifact_path.exists():
        raise ArchiveInspectionError(f"Artifact does not exist: '{artifact_path}'.")
    if not artifact_path.is_file():
        raise ArchiveInspectionError(f"Artifact is not a regular file: '{artifact_path}'.")

    sha256, size_bytes = compute_sha256(artifact_path)
    artifact_type = detect_artifact_type(artifact_path)
    enforce_zip_offset = artifact_type in {"apk", "aab"}

    libraries: list[NativeLibraryReport] = []

    try:
        with artifact_path.open("rb") as raw_file, zipfile.ZipFile(
            raw_file, "r"
        ) as archive:
            so_infos = [
                info
                for info in archive.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".so")
            ]
            so_infos.sort(key=lambda item: item.filename)

            for info in so_infos:
                entry_path = info.filename
                filename = Path(entry_path).name
                abi = detect_abi_from_entry(entry_path)
                compressed = info.compress_type != zipfile.ZIP_STORED

                zip_offset: int | None = None
                zip_aligned: bool | None = None
                if not compressed:
                    zip_offset = _read_zip_data_offset(raw_file, info)
                    zip_aligned = (zip_offset % PAGE_SIZE_16K) == 0

                try:
                    so_bytes = archive.read(info)
                except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
                    raise ArchiveInspectionError(
                        f"Failed to read ZIP entry '{entry_path}': {exc}"
                    ) from exc

                elf = parse_elf_bytes(so_bytes)
                if abi == "unknown" and elf.machine in ABI_64BIT:
                    abi = elf.machine

                is_64bit = abi in ABI_64BIT or elf.elf_class == "ELF64"
                runtime_family = classify_ai_runtime(filename)
                is_ai = runtime_family is not None

                failure_reasons: list[str] = []
                if is_64bit:
                    if not elf.valid_elf:
                        failure_reasons.append(
                            elf.error or "Invalid ELF64 binary structure."
                        )
                    elif elf.elf_16k_aligned is False:
                        min_hex = (
                            hex(elf.min_p_align)
                            if elf.min_p_align is not None
                            else "unknown"
                        )
                        failure_reasons.append(
                            f"ELF64 PT_LOAD alignment is {min_hex} (< 0x4000 / 16 KB)."
                        )

                    if enforce_zip_offset and not compressed and zip_aligned is False:
                        failure_reasons.append(
                            f"Uncompressed ZIP data offset {hex(zip_offset or 0)} is not 16 KB aligned."
                        )

                if not is_64bit:
                    status = "info"
                elif failure_reasons:
                    status = "fail"
                else:
                    status = "pass"

                libraries.append(
                    NativeLibraryReport(
                        entry_path=entry_path,
                        filename=filename,
                        abi=abi,
                        is_64bit_abi=is_64bit,
                        runtime_family=runtime_family,
                        is_ai_runtime=is_ai,
                        compressed=compressed,
                        zip_data_offset=zip_offset,
                        zip_16k_aligned=zip_aligned,
                        zip_check_enforced=enforce_zip_offset and is_64bit and not compressed,
                        elf=elf,
                        status=status,
                        failure_reasons=tuple(failure_reasons),
                    )
                )
    except ArchiveInspectionError:
        raise
    except (zipfile.BadZipFile, OSError, EOFError, struct.error) as exc:
        raise ArchiveInspectionError(
            f"Invalid or corrupted ZIP/APK/AAB/AAR archive '{artifact_path}': {exc}"
        ) from exc

    ai_libs = [lib for lib in libraries if lib.is_ai_runtime]
    failed_ai = [lib for lib in ai_libs if lib.status == "fail"]
    failed_non_ai = [
        lib for lib in libraries if (not lib.is_ai_runtime) and lib.status == "fail"
    ]
    total_padding_delta = sum(
        lib.elf.padding_delta_bytes for lib in libraries if lib.is_64bit_abi
    )

    return ArchiveReport(
        artifact_path=str(artifact_path),
        artifact_type=artifact_type,
        sha256=sha256,
        size_bytes=size_bytes,
        total_so_count=len(libraries),
        ai_runtime_so_count=len(ai_libs),
        failed_ai_so_count=len(failed_ai),
        failed_non_ai_so_count=len(failed_non_ai),
        total_elf_16k_padding_delta_bytes=total_padding_delta,
        libraries=tuple(libraries),
    )
