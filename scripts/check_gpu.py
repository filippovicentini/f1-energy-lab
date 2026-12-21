"""Print GPU info and run a small bf16 matmul.

Usage:
    uv run python scripts/check_gpu.py              # fails if no CUDA device
    uv run python scripts/check_gpu.py --allow-cpu  # CPU fallback (CI)
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-cpu", action="store_true", help="run on CPU if no CUDA device")
    parser.add_argument("--size", type=int, default=4096, help="square matmul size")
    args = parser.parse_args(argv)

    try:
        import torch
    except ImportError:
        print(
            "PyTorch is not installed. Run `uv sync --extra cu132` (GPU) or `uv sync --extra cpu`.",
            file=sys.stderr,
        )
        return 2

    from f1el.gpu import run_check

    if not torch.cuda.is_available():
        if not args.allow_cpu:
            print(
                f"No CUDA device visible to torch {torch.__version__} "
                f"(CUDA build: {torch.version.cuda}). "
                "On the RTX 5070 machine install a CUDA build: "
                "`uv sync --extra cu132` (or `--extra cu128` on older drivers).",
                file=sys.stderr,
            )
            return 1
        print("No CUDA device: running on CPU (--allow-cpu).")

    report = run_check(size=args.size)
    print(report.format())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
