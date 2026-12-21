"""GPU sanity check: device info plus a small bf16 matmul.

Used by ``scripts/check_gpu.py``. Kept inside the package so it can be tested.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

# bf16 has an 8-bit mantissa: relative error vs fp32 on a K=4096 matmul of
# standard-normal inputs is ~1e-2. 5e-2 leaves margin and still catches garbage.
BF16_REL_TOL = 5e-2


@dataclass(frozen=True)
class GpuReport:
    torch_version: str
    cuda_build: str | None
    device: str
    device_name: str
    capability: tuple[int, int] | None
    total_vram_gib: float | None
    bf16_supported: bool
    matmul_size: int
    matmul_ms: float
    tflops: float
    rel_error_vs_fp32: float

    @property
    def ok(self) -> bool:
        return self.rel_error_vs_fp32 < BF16_REL_TOL

    def format(self) -> str:
        cap = f"sm_{self.capability[0]}{self.capability[1]}" if self.capability else "n/a"
        vram = f"{self.total_vram_gib:.1f} GiB" if self.total_vram_gib is not None else "n/a"
        lines = [
            f"torch            : {self.torch_version}",
            f"CUDA build       : {self.cuda_build or 'none (CPU build)'}",
            f"device           : {self.device}",
            f"device name      : {self.device_name}",
            f"compute cap.     : {cap}",
            f"total VRAM       : {vram}",
            f"bf16 supported   : {self.bf16_supported}",
            f"bf16 matmul      : {self.matmul_size}x{self.matmul_size}, "
            f"{self.matmul_ms:.2f} ms, {self.tflops:.1f} TFLOPS",
            f"rel. err vs fp32 : {self.rel_error_vs_fp32:.2e} (tol {BF16_REL_TOL:.0e})",
            f"status           : {'OK' if self.ok else 'FAILED'}",
        ]
        return "\n".join(lines)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_check(size: int = 4096, repeats: int = 10, device: str | None = None) -> GpuReport:
    """Collect device info and time a bf16 matmul on ``device``.

    ``device`` defaults to ``cuda`` when available, otherwise ``cpu``.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        name = props.name
        capability: tuple[int, int] | None = (props.major, props.minor)
        vram: float | None = props.total_memory / 2**30
        bf16 = torch.cuda.is_bf16_supported()
    else:
        name, capability, vram, bf16 = "CPU", None, None, True

    gen = torch.Generator(device="cpu").manual_seed(0)
    a32 = torch.randn(size, size, generator=gen).to(dev)
    b32 = torch.randn(size, size, generator=gen).to(dev)
    a16, b16 = a32.to(torch.bfloat16), b32.to(torch.bfloat16)

    # Warm-up (cuBLAS handle creation, kernel selection).
    for _ in range(2):
        torch.matmul(a16, b16)
    _sync(dev)

    t0 = time.perf_counter()
    for _ in range(repeats):
        out = torch.matmul(a16, b16)
    _sync(dev)
    elapsed = (time.perf_counter() - t0) / repeats

    # Reference in fp32 with TF32 disabled so it is a true fp32 product.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        ref = torch.matmul(a32, b32)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    rel_err = (torch.linalg.norm(out.float() - ref) / torch.linalg.norm(ref)).item()

    return GpuReport(
        torch_version=torch.__version__,
        cuda_build=torch.version.cuda,
        device=str(dev),
        device_name=name,
        capability=capability,
        total_vram_gib=vram,
        bf16_supported=bf16,
        matmul_size=size,
        matmul_ms=elapsed * 1e3,
        tflops=2 * size**3 / elapsed / 1e12,
        rel_error_vs_fp32=rel_err,
    )
