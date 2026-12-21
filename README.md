# F1 Energy Lab

**Do Formula 1 drivers and teams manage energy optimally under the 2026 power-unit rules, and where is lap time lost?**

The 2026 regulations split power roughly 50/50 between the combustion engine and the electric motor. This project:

1. **Analysis** compares 2025 and 2026 telemetry to detect lift-and-coast, clipping (speed drop at full throttle on straights) and recharge zones.
2. **Self-supervised model** trains a transformer on distance-resampled laps to get embeddings and anomaly scores.
3. **Reinforcement learning** pairs a simplified longitudinal lap simulator with an agent that decides where to deploy and where to harvest energy, so its strategy can be compared with the real one.

> Status: **Phase 2: energy heuristics** (first results in
> [`reports/findings_v1.md`](reports/findings_v1.md)). See [`docs/PLAN.md`](docs/PLAN.md) for the roadmap and
> [`docs/decisions.md`](docs/decisions.md) for changes to it.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is installed automatically.

Pick **one** PyTorch build:

| Machine | Command | Notes |
| --- | --- | --- |
| NVIDIA GPU (RTX 50xx / Blackwell) | `uv sync --extra cu132` | Recommended. CUDA 13.2, needs a recent NVIDIA driver. |
| NVIDIA GPU, older driver | `uv sync --extra cu128` | CUDA 12.8 (minimum for Blackwell); PyTorch stopped cu128 builds at 2.11. |
| CPU only / CI | `uv sync --extra cpu` | |

Check the GPU:

```bash
uv run python scripts/check_gpu.py
```

It prints device, compute capability, VRAM and runs a bf16 matmul checked against fp32.

## Data

```bash
uv run python -m f1el.data build --season 2025 2026
```

Downloads 2025 and 2026 qualifying and race sessions from [OpenF1](https://openf1.org)
(free, no account), cuts and cleans laps, and resamples each lap onto a 10 m distance
grid. About 2.5 hours because of OpenF1's rate limits; interrupt and rerun at will, it
resumes. The report lands in `reports/data/`. Dataset layout, columns, exclusion rules
and known data quirks: [`docs/data.md`](docs/data.md).

## Energy heuristics (Phase 2)

```bash
uv run python -m f1el.analysis
```

Segments every circuit raced in both seasons (corners, braking zones, straights),
aligns 2026 on 2025 by matching corners, and detects lift-and-coast, clipping (speed
falling or flat at full throttle) and a recharge proxy on dry push laps. Writes
aggregated tables and Plotly figures to `reports/phase2/` in about two minutes; the
notebook [`notebooks/02_energy_heuristics.ipynb`](notebooks/02_energy_heuristics.ipynb)
walks through them. Observations, measured vs hypothesis:
[`reports/findings_v1.md`](reports/findings_v1.md).

## Development

```bash
uv run pre-commit install   # once
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
```

## Layout

```
src/f1el/
├── data/       # download, cache, cleaning, distance resampling
├── track/      # circuit segmentation (straights, corners, braking zones)
├── analysis/   # energy heuristics, 2025 vs 2026 comparison
├── models/     # self-supervised model
├── sim/        # vehicle simulator + Gymnasium environment
├── rl/         # agent training and evaluation
└── viz/        # reusable Plotly figures
configs/        # YAML: sessions, hyperparameters, regulation parameters
notebooks/      # exploration only; logic lives in src/
scripts/        # CLI entry points
tests/
reports/        # exported figures and results
data/           # git-ignored (raw/, interim/, processed/)
```

## Data and licence

Telemetry comes from [OpenF1](https://openf1.org) and the calendar from [Jolpica](https://github.com/jolpica/jolpica-f1). Raw telemetry is **never** committed; only derived, aggregated data is published. Non-commercial use. This project is unofficial and not associated with Formula 1 or the FIA.

Code is released under the [MIT License](LICENSE).
