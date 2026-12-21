from __future__ import annotations

import numpy as np
import pandas as pd

from f1el.data.report import length_consistency


def _sessions(rows: list[tuple[str, float]], ref: float = 5000.0) -> pd.DataFrame:
    return pd.DataFrame(
        [{"circuit": c, "length_median_m": m, "length_ref_m": ref} for c, m in rows]
    )


def test_consistent_circuit_passes_even_far_from_official() -> None:
    # -2% from official, but every session agrees: passes.
    df = length_consistency(_sessions([("a", 4900.0), ("a", 4905.0), ("a", 4898.0)]))
    row = df.iloc[0]
    assert row["sessions"] == 3
    assert row["consistent"] and row["official_ok"] and row["ok"]
    assert abs(row["official_err"] + 0.02) < 0.002


def test_inconsistent_circuit_fails() -> None:
    # 1.2% spread between sessions (e.g. one season with a different x/y scale).
    df = length_consistency(_sessions([("a", 4900.0), ("a", 4960.0)]))
    assert not df.iloc[0]["consistent"] and not df.iloc[0]["ok"]


def test_far_from_official_fails_and_single_session_is_official_only() -> None:
    df = length_consistency(
        _sessions([("far", 4800.0), ("far", 4801.0), ("solo", 4950.0), ("gone", np.nan)])
    ).set_index("circuit")
    assert not df.loc["far", "official_ok"] and not df.loc["far", "ok"]
    assert pd.isna(df.loc["solo", "consistent"]) and df.loc["solo", "ok"]
    assert "gone" not in df.index
