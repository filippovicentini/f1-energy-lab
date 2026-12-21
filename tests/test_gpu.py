from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from f1el.gpu import run_check  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_gpu.py"


def test_bf16_matmul_on_cpu_is_close_to_fp32() -> None:
    report = run_check(size=256, repeats=2, device="cpu")
    assert report.ok, report.format()
    assert report.tflops > 0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_bf16_matmul_on_cuda() -> None:
    report = run_check(size=1024, repeats=3, device="cuda")
    assert report.ok, report.format()
    assert report.bf16_supported


def test_script_allow_cpu_exits_zero() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--allow-cpu", "--size", "128"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "status           : OK" in result.stdout
