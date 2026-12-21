"""End-to-end check on real data. Run with: uv run pytest --run-network -m network"""

from __future__ import annotations

from pathlib import Path

import pytest

from f1el import config
from f1el.data import catalog, openf1, process, report


@pytest.mark.network
def test_real_sessions_lap_length_is_consistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F1EL_DATA_DIR", str(tmp_path))
    with openf1.make_client() as of, catalog.make_jolpica_client() as jp:
        cat = catalog.build_catalog(of, jp, [2025, 2026], ["Qualifying"], circuits=["albert_park"])
        assert len(cat.sessions) == 2
        for r in cat.sessions:
            openf1.download_session(of, r)

    results = [process.process_session(r) for r in cat.sessions]
    medians = []
    for res in results:
        valid = res.laps[res.laps["exclusion"] == ""]
        assert len(valid) > 50
        medians.append(float(valid["length_m"].median()))
    # Acceptance criterion: 2025 and 2026 agree within 0.5%, and both are within
    # 3% of the official (centreline) length.
    assert (max(medians) - min(medians)) / min(medians) < report.CONSISTENCY_TOLERANCE
    official = config.load("circuits")["circuits"]["albert_park"]["length_km"] * 1000
    assert all(abs(m / official - 1) < report.OFFICIAL_TOLERANCE for m in medians)

    res = results[-1]
    valid = res.laps[res.laps["exclusion"] == ""]

    # Resampled laps are consistent with their lap length and grid step.
    step = config.load("data")["resample"]["step_m"]
    per_lap = res.resampled.groupby(["driver_number", "lap_number"])["distance"]
    assert (per_lap.diff().dropna().round(3) == step).all()
    assert (
        (valid.set_index(["driver_number", "lap_number"])["length_m"] - per_lap.max()) < step
    ).all()
