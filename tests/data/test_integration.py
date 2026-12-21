"""End-to-end check on real data. Run with: uv run pytest --run-network -m network"""

from __future__ import annotations

from pathlib import Path

import pytest

from f1el import config
from f1el.data import catalog, openf1, process


@pytest.mark.network
def test_real_session_lap_length_within_one_percent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F1EL_DATA_DIR", str(tmp_path))
    with openf1.make_client() as of, catalog.make_jolpica_client() as jp:
        cat = catalog.build_catalog(of, jp, [2026], ["Qualifying"], circuits=["albert_park"])
        assert len(cat.sessions) == 1
        ref = cat.sessions[0]
        openf1.download_session(of, ref)

    res = process.process_session(ref)
    valid = res.laps[res.laps["exclusion"] == ""]
    assert len(valid) > 50
    official = config.load("circuits")["circuits"][ref.circuit]["length_km"] * 1000
    assert abs(valid["length_m"].median() / official - 1) < 0.01

    # Resampled laps are consistent with their lap length and grid step.
    step = config.load("data")["resample"]["step_m"]
    per_lap = res.resampled.groupby(["driver_number", "lap_number"])["distance"]
    assert (per_lap.diff().dropna().round(3) == step).all()
    assert (
        (valid.set_index(["driver_number", "lap_number"])["length_m"] - per_lap.max()) < step
    ).all()
