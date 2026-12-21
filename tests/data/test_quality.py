from __future__ import annotations

import pandas as pd

from f1el.data import quality as q

T0 = pd.Timestamp("2025-03-16 04:00:00", tz="UTC")


def ts(s: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(seconds=s)


def _laps(n_drivers: int = 2, n_laps: int = 10, lap_s: float = 90.0) -> pd.DataFrame:
    rows = []
    for d in range(1, n_drivers + 1):
        for lap in range(1, n_laps + 1):
            rows.append(
                {
                    "driver_number": d,
                    "lap_number": lap,
                    "date_start": ts((lap - 1) * lap_s + d),  # driver 1 leads
                    "lap_duration": lap_s,
                    "is_pit_out_lap": False,
                }
            )
    return pd.DataFrame(rows)


def _rc(rows: list[tuple[float, int | None, str, str | None, str | None]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"date": ts(t), "lap_number": lap, "message": m, "flag": f, "scope": sc}
            for t, lap, m, f, sc in rows
        ]
    )


def test_safety_car_window_ends_after_restart_lap() -> None:
    laps = _laps()
    rc = _rc(
        [
            (100, 2, "SAFETY CAR DEPLOYED", None, None),
            (400, 5, "SAFETY CAR IN THIS LAP", None, None),
        ]
    )
    w = q.neutralisation_windows(rc, ts(10_000), q.leader_lap_starts(laps))
    assert [x.kind for x in w] == ["sc"]
    # SC in at end of lap 5 -> restart lap 6 -> window ends when lap 7 starts.
    assert w[0].end == ts(6 * 90 + 1)
    reason = q.lap_exclusions(laps, "Race", w)
    d1 = reason[laps["driver_number"] == 1].tolist()
    assert d1[1:6] == [q.SAFETY_CAR] * 5  # laps 2-6
    assert d1[0] == q.RACE_LAP_1
    assert d1[6:] == ["", "", "", ""]


def test_vsc_window_and_virtual_not_counted_as_sc() -> None:
    laps = _laps()
    rc = _rc(
        [
            (200, 3, "VSC DEPLOYED", None, None),
            (260, 3, "VSC ENDING", None, None),
            (500, 6, "VIRTUAL SAFETY CAR DEPLOYED", None, None),
            (550, 7, "VIRTUAL SAFETY CAR ENDING", None, None),
        ]
    )
    w = q.neutralisation_windows(rc, ts(10_000), q.leader_lap_starts(laps))
    assert [x.kind for x in w] == ["vsc", "vsc"]
    assert (w[0].start, w[0].end) == (ts(200), ts(260))


def test_red_flag_until_green() -> None:
    rc = _rc([(300, 4, "RED FLAG", "RED", "Track"), (900, None, "GREEN LIGHT", "GREEN", "Track")])
    w = q.neutralisation_windows(rc, ts(10_000))
    assert [(x.kind, x.start, x.end) for x in w] == [("red", ts(300), ts(900))]


def test_text_only_red_flag_closes_safety_car_and_covers_restart_lap() -> None:
    # Monza 2026: SC deployed, then a red flag sent only as text (flag is null),
    # no "SAFETY CAR IN THIS LAP"; the race resumes with "SESSION STARTED".
    laps = _laps()
    rc = _rc(
        [
            (100, 2, "SAFETY CAR DEPLOYED", None, None),
            (150, 2, "RED FLAG - RACE SUSPENDED", None, None),
            (300, 4, "SESSION STARTED", None, None),
            (600, 7, "INCIDENT INVOLVING CAR 1 (VER) NOTED - RED FLAG INFRINGEMENT", None, None),
            (900, 10, "CHEQUERED FLAG", "CHEQUERED", "Track"),
        ]
    )
    w = q.neutralisation_windows(rc, ts(10_000), q.leader_lap_starts(laps), is_race=True)
    assert [(x.kind, x.start, x.end) for x in w] == [
        ("sc", ts(100), ts(150)),
        # lap 4 starts at 271, so laps 5 (361) and 6 (451) start after the resumption
        ("red", ts(150), ts(5 * 90 + 1)),
    ]
    reason = q.lap_exclusions(laps, "Race", w)
    d1 = reason[laps["driver_number"] == 1].tolist()
    assert d1[5:] == ["", "", "", "", ""]  # from lap 6 on, green running
    assert set(d1[1:5]) <= {q.SAFETY_CAR, q.RED_FLAG}


def test_neutralisation_beats_pit_flags() -> None:
    # Safety car through the pit lane: every car is flagged "pit out".
    laps = _laps()
    laps.loc[laps["lap_number"] == 3, "is_pit_out_lap"] = True
    rc = _rc(
        [
            (100, 2, "SAFETY CAR DEPLOYED", None, None),
            (400, 5, "SAFETY CAR IN THIS LAP", None, None),
        ]
    )
    w = q.neutralisation_windows(rc, ts(10_000), q.leader_lap_starts(laps))
    reason = q.lap_exclusions(laps, "Race", w)
    assert (reason[laps["lap_number"].isin([2, 3])] == q.SAFETY_CAR).all()


def test_pit_in_is_lap_before_pit_out_and_index_is_preserved() -> None:
    laps = _laps().sample(frac=1.0, random_state=0)  # shuffled input
    m = (laps["driver_number"] == 2) & (laps["lap_number"] == 6)
    laps.loc[m, "is_pit_out_lap"] = True
    reason = q.lap_exclusions(laps, "Qualifying", [])
    assert reason.index.equals(laps.index)
    pit_in = (laps["driver_number"] == 2) & (laps["lap_number"] == 5)
    assert reason[pit_in].item() == q.PIT_IN
    assert reason[m].item() == q.PIT_OUT
    assert (reason[laps["driver_number"] == 1] == "").all()


def test_missing_lap_time_is_excluded() -> None:
    laps = _laps()
    laps.loc[laps.index[-1], "lap_duration"] = float("nan")
    reason = q.lap_exclusions(laps, "Qualifying", [])
    assert reason.iloc[-1] == q.NO_LAP_TIME


def test_deleted_laps_are_parsed_from_messages() -> None:
    rc = pd.DataFrame(
        {
            "message": [
                "CAR 87 (BEA) LAP DELETED - TRACK LIMITS AT TURN 10 LAP 2 16:01:40",
                "CAR 27 (HUL) TIME 2:09.192 DELETED - TRACK LIMITS AT TURN 9 LAP 5 16:07:52",
                "CAR 30 (LAW) LAP DELETED - TRACK LIMITS AT TURN 3 LAP 6 16:10:18 (PIT)",
                "GREEN LIGHT - PIT EXIT OPEN",
                None,
            ]
        }
    )
    assert q.deleted_laps(rc) == {(87, 2), (27, 5), (30, 6)}


def test_tyre_labels_and_push_ratio() -> None:
    laps = _laps(n_drivers=1, n_laps=6)
    laps["lap_duration"] = [90.0, 91.0, 92.0, 80.0, 81.0, 95.0]
    stints = pd.DataFrame(
        {
            "driver_number": [1, 1],
            "stint_number": [1, 2],
            "lap_start": [1, 4],
            "lap_end": [3, 6],
            "compound": ["MEDIUM", "SOFT"],
            "tyre_age_at_start": [0, 2],
        }
    )
    labels = q.tyre_labels(laps, stints)
    assert labels["compound"].tolist() == ["MEDIUM"] * 3 + ["SOFT"] * 3
    assert labels["tyre_age"].tolist() == [0, 1, 2, 2, 3, 4]
    laps = pd.concat([laps, labels], axis=1)
    valid = pd.Series(True, index=laps.index)
    ratio = q.push_ratio(laps, "Race", valid)
    assert ratio.iloc[0] == 90.0 / 91.0  # stint 1 median
    assert ratio.iloc[3] == 80.0 / 81.0  # stint 2 median
    quali = q.push_ratio(laps, "Qualifying", valid)
    assert quali.min() == 1.0 and quali.iloc[3] == 1.0
