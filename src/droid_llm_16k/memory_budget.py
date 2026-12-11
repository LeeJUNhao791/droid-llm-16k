"""Deterministic 16 KB page-padding & KV-cache memory pressure estimator."""

from __future__ import annotations

from dataclasses import dataclass

KV_QUANT_BYTES_PER_ELEM: dict[str, float] = {
    "fp16": 2.0,
    "q8_0": 34.0 / 32.0,  # 32 int8 elements + 2-byte fp16 block scale
    "q4_0": 18.0 / 32.0,  # 32 int4 elements (16 B) + 2-byte fp16 block scale
}

DEFAULT_CONTEXT_LEN = 4096
DEFAULT_DEVICE_RAM_GB = 8.0
DEFAULT_USABLE_RAM_RATIO = 0.45
DEFAULT_KV_QUANT = "fp16"
DEFAULT_LAYERS = 32
DEFAULT_KV_HEADS = 8
DEFAULT_HEAD_DIM = 128
DEFAULT_RUNTIME_OVERHEAD_MB = 256.0
PAGE_ROUNDING_FACTOR_16K = 0.02

ESTIMATION_DISCLAIMER = (
    "Static pre-flight estimate based on model size, KV-cache tensor geometry, "
    "and 16 KB page-rounding overhead — NOT a physical-device PSS/RSS measurement."
)


class MemoryBudgetConfigError(ValueError):
    """Raised when memory budget parameters are invalid."""


@dataclass(frozen=True)
class MemoryBudgetReport:
    """Structured output for the deterministic memory pressure check."""

    status: str  # "pass" | "fail" | "skipped"
    estimation_disclaimer: str
    formula: str
    model_mb: float | None
    context_len: int
    device_ram_gb: float
    usable_ram_ratio: float
    kv_quant: str
    layers: int
    kv_heads: int
    head_dim: int
    runtime_overhead_mb: float
    kv_cache_mb: float
    elf_16k_padding_mb: float
    mmap_16k_rounding_mb: float
    total_page_padding_mb: float
    estimated_peak_mb: float | None
    usable_budget_mb: float
    headroom_mb: float | None
    utilization_pct: float | None
    reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "estimation_disclaimer": self.estimation_disclaimer,
            "formula": self.formula,
            "inputs": {
                "model_mb": self.model_mb,
                "context_len": self.context_len,
                "device_ram_gb": self.device_ram_gb,
                "usable_ram_ratio": self.usable_ram_ratio,
                "kv_quant": self.kv_quant,
                "layers": self.layers,
                "kv_heads": self.kv_heads,
                "head_dim": self.head_dim,
                "runtime_overhead_mb": self.runtime_overhead_mb,
            },
            "breakdown_mb": {
                "kv_cache_mb": round(self.kv_cache_mb, 2),
                "elf_16k_padding_mb": round(self.elf_16k_padding_mb, 4),
                "mmap_16k_rounding_mb": round(self.mmap_16k_rounding_mb, 2),
                "total_page_padding_mb": round(self.total_page_padding_mb, 2),
                "estimated_peak_mb": (
                    round(self.estimated_peak_mb, 2)
                    if self.estimated_peak_mb is not None
                    else None
                ),
                "usable_budget_mb": round(self.usable_budget_mb, 2),
                "headroom_mb": (
                    round(self.headroom_mb, 2) if self.headroom_mb is not None else None
                ),
            },
            "utilization_pct": (
                round(self.utilization_pct, 2)
                if self.utilization_pct is not None
                else None
            ),
            "reason": self.reason,
        }


def estimate_memory_budget(
    *,
    model_mb: float | None,
    elf_16k_padding_delta_bytes: int = 0,
    context_len: int = DEFAULT_CONTEXT_LEN,
    device_ram_gb: float = DEFAULT_DEVICE_RAM_GB,
    usable_ram_ratio: float = DEFAULT_USABLE_RAM_RATIO,
    kv_quant: str = DEFAULT_KV_QUANT,
    layers: int = DEFAULT_LAYERS,
    kv_heads: int = DEFAULT_KV_HEADS,
    head_dim: int = DEFAULT_HEAD_DIM,
    runtime_overhead_mb: float = DEFAULT_RUNTIME_OVERHEAD_MB,
) -> MemoryBudgetReport:
    """Compute static pre-flight 16 KB page-padding & KV-cache RAM pressure."""
    if kv_quant not in KV_QUANT_BYTES_PER_ELEM:
        valid = ", ".join(sorted(KV_QUANT_BYTES_PER_ELEM))
        raise MemoryBudgetConfigError(
            f"Unsupported --kv-quant '{kv_quant}'. Choose one of: {valid}."
        )
    if context_len <= 0:
        raise MemoryBudgetConfigError("--context-len must be > 0.")
    if device_ram_gb <= 0:
        raise MemoryBudgetConfigError("--device-ram-gb must be > 0.")
    if not (0.0 < usable_ram_ratio <= 1.0):
        raise MemoryBudgetConfigError("--usable-ram-ratio must be in (0.0, 1.0].")
    if layers <= 0 or kv_heads <= 0 or head_dim <= 0:
        raise MemoryBudgetConfigError("--layers, --kv-heads, and --head-dim must be > 0.")
    if runtime_overhead_mb < 0:
        raise MemoryBudgetConfigError("--runtime-overhead-mb must be >= 0.")
    if model_mb is not None and model_mb <= 0:
        raise MemoryBudgetConfigError("--model-mb must be > 0.")

    bytes_per_elem = KV_QUANT_BYTES_PER_ELEM[kv_quant]
    kv_cache_bytes = 2 * layers * kv_heads * head_dim * context_len * bytes_per_elem
    kv_cache_mb = kv_cache_bytes / (1024.0 * 1024.0)
    elf_padding_mb = max(0, elf_16k_padding_delta_bytes) / (1024.0 * 1024.0)
    usable_budget_mb = device_ram_gb * 1024.0 * usable_ram_ratio

    formula = (
        "estimated_peak_mb = model_mb + kv_cache_mb + runtime_overhead_mb + "
        "elf_16k_padding_mb + 0.02 * (model_mb + kv_cache_mb); "
        "kv_cache_mb = (2 * layers * kv_heads * head_dim * context_len * bytes_per_elem) / 2^20; "
        "usable_budget_mb = device_ram_gb * 1024 * usable_ram_ratio"
    )

    if model_mb is None:
        return MemoryBudgetReport(
            status="skipped",
            estimation_disclaimer=ESTIMATION_DISCLAIMER,
            formula=formula,
            model_mb=None,
            context_len=context_len,
            device_ram_gb=device_ram_gb,
            usable_ram_ratio=usable_ram_ratio,
            kv_quant=kv_quant,
            layers=layers,
            kv_heads=kv_heads,
            head_dim=head_dim,
            runtime_overhead_mb=runtime_overhead_mb,
            kv_cache_mb=kv_cache_mb,
            elf_16k_padding_mb=elf_padding_mb,
            mmap_16k_rounding_mb=0.0,
            total_page_padding_mb=elf_padding_mb,
            estimated_peak_mb=None,
            usable_budget_mb=usable_budget_mb,
            headroom_mb=None,
            utilization_pct=None,
            reason="Skipped OOM budget gate because --model-mb was not provided.",
        )

    mmap_rounding_mb = PAGE_ROUNDING_FACTOR_16K * (model_mb + kv_cache_mb)
    total_padding_mb = elf_padding_mb + mmap_rounding_mb
    estimated_peak_mb = model_mb + kv_cache_mb + runtime_overhead_mb + total_padding_mb
    headroom_mb = usable_budget_mb - estimated_peak_mb
    utilization_pct = (estimated_peak_mb / usable_budget_mb) * 100.0

    if estimated_peak_mb > usable_budget_mb:
        status = "fail"
        reason = (
            f"Estimated peak RAM ({estimated_peak_mb:.1f} MiB) exceeds usable app budget "
            f"({usable_budget_mb:.1f} MiB for {device_ram_gb:g} GiB device at "
            f"{usable_ram_ratio * 100:.0f}% budget ratio)."
        )
    else:
        status = "pass"
        reason = None

    return MemoryBudgetReport(
        status=status,
        estimation_disclaimer=ESTIMATION_DISCLAIMER,
        formula=formula,
        model_mb=model_mb,
        context_len=context_len,
        device_ram_gb=device_ram_gb,
        usable_ram_ratio=usable_ram_ratio,
        kv_quant=kv_quant,
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        runtime_overhead_mb=runtime_overhead_mb,
        kv_cache_mb=kv_cache_mb,
        elf_16k_padding_mb=elf_padding_mb,
        mmap_16k_rounding_mb=mmap_rounding_mb,
        total_page_padding_mb=total_padding_mb,
        estimated_peak_mb=estimated_peak_mb,
        usable_budget_mb=usable_budget_mb,
        headroom_mb=headroom_mb,
        utilization_pct=utilization_pct,
        reason=reason,
    )
