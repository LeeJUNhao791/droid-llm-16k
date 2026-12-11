"""Synthetic ELF64 and 16 KB-aligned/misaligned ZIP/APK/AAB/AAR builders for tests."""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import zipfile

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

PAGE_SIZE_16K = 16384


def build_synthetic_elf64(
    *,
    p_align: int = 0x4000,
    e_machine: int = 183,  # EM_AARCH64
    p_memsz: int = 0x5000,
    extra_load_align: int | None = None,
) -> bytes:
    """Build a minimal valid little-endian ELF64 binary with 1 or 2 PT_LOAD segments."""
    phnum = 2 if extra_load_align is not None else 1
    e_phoff = 64
    e_phentsize = 56

    e_ident = bytes([
        0x7F, ord("E"), ord("L"), ord("F"),
        2,  # ELFCLASS64
        1,  # ELFDATA2LSB
        1,  # EV_CURRENT
        0,  # ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0,
    ])
    elf_header = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        3,            # e_type = ET_DYN
        e_machine,    # e_machine
        1,            # e_version
        0,            # e_entry
        e_phoff,      # e_phoff
        0,            # e_shoff
        0,            # e_flags
        64,           # e_ehsize
        e_phentsize,  # e_phentsize
        phnum,        # e_phnum
        0,            # e_shentsize
        0,            # e_shnum
        0,            # e_shstrndx
    )
    assert len(elf_header) == 64

    ph1 = struct.pack(
        "<IIQQQQQQ",
        1,       # PT_LOAD
        5,       # PF_R | PF_X
        0,       # p_offset
        0,       # p_vaddr
        0,       # p_paddr
        0x1000,  # p_filesz
        p_memsz, # p_memsz
        p_align, # p_align
    )
    ph_table = ph1
    if extra_load_align is not None:
        ph2 = struct.pack(
            "<IIQQQQQQ",
            1,                # PT_LOAD
            6,                # PF_R | PF_W
            0x4000,           # p_offset
            0x4000,           # p_vaddr
            0x4000,           # p_paddr
            0x1000,           # p_filesz
            0x2000,           # p_memsz
            extra_load_align, # p_align
        )
        ph_table += ph2

    return elf_header + ph_table + b"\x00" * 64


def build_synthetic_elf32(e_machine: int = 40) -> bytes:
    """Build a minimal valid ELF32 header (armeabi-v7a)."""
    e_ident = bytes([
        0x7F, ord("E"), ord("L"), ord("F"),
        1,  # ELFCLASS32
        1,  # ELFDATA2LSB
        1,  # EV_CURRENT
        0, 0, 0, 0, 0, 0, 0, 0, 0,
    ])
    header = e_ident + struct.pack(
        "<HHIIIIIHHHHHH",
        3, e_machine, 1, 0, 52, 0, 0, 52, 32, 0, 0, 0, 0
    )
    return header


def write_synthetic_archive(
    dest: Path,
    entries: list[tuple[str, bytes, bool, bool]],
) -> Path:
    """Create a ZIP/APK/AAB/AAR archive.

    Each tuple in ``entries`` is ``(entry_name, payload, compressed, align_16k)``.
    When ``compressed=False`` and ``align_16k=True``, ZIP extra-field padding is
    inserted so the payload starts at an exact multiple of 16384 bytes.
    """
    with zipfile.ZipFile(dest, "w") as zf:
        for name, payload, compressed, align_16k in entries:
            info = zipfile.ZipInfo(name)
            info.compress_type = (
                zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
            )
            if not compressed:
                current_pos = zf.fp.tell()
                base_data_offset = current_pos + 30 + len(name.encode("utf-8"))
                rem = base_data_offset % PAGE_SIZE_16K
                if align_16k:
                    pad = (PAGE_SIZE_16K - rem) % PAGE_SIZE_16K
                    info.extra = b"\x00" * pad
                else:
                    # Force non-16K-aligned offset (e.g. +4 bytes off if it happened to align).
                    if rem == 0:
                        info.extra = b"\x00" * 4
            zf.writestr(info, payload)
    return dest
