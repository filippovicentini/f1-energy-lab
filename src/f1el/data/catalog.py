"""Build the list of sessions to process: OpenF1 sessions cross-checked with Jolpica.

Events are keyed by circuit + date, never by name (the 2026 "Bahrain Grand Prix"
was held at Sepang).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from f1el import config
from f1el.data import openf1
from f1el.data.http import HttpClient
from f1el.data.storage import SessionRef

log = logging.getLogger(__name__)

# OpenF1 session date vs Jolpica race date: qualifying is usually 1 day before,
# but some weekends have different formats (e.g. Saturday-night races).
MAX_DATE_DIFF_DAYS = 3


@dataclass
class Catalog:
    sessions: list[SessionRef] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def circuit_lookup() -> dict[str, str]:
    """OpenF1 ``circuit_short_name`` -> circuit slug."""
    circuits = config.load("circuits")["circuits"]
    return {v["openf1"]: slug for slug, v in circuits.items()}


def make_jolpica_client() -> HttpClient:
    cfg = config.load("data")["jolpica"]
    return HttpClient(
        cfg["base_url"],
        max_per_second=cfg["max_per_second"],
        max_per_minute=cfg["max_per_minute"],
        timeout_s=cfg["timeout_s"],
        max_retries=cfg["max_retries"],
    )


def jolpica_calendar(client: HttpClient, season: int) -> pd.DataFrame:
    data = client.get_json(f"{season}/races/", params={"limit": 100})
    races = data["MRData"]["RaceTable"]["Races"]
    return pd.DataFrame(
        {
            "round": [int(r["round"]) for r in races],
            "race_name": [r["raceName"] for r in races],
            "jolpica_circuit": [r["Circuit"]["circuitId"] for r in races],
            "race_date": pd.to_datetime([r["date"] for r in races]).date,
        }
    )


def build_catalog(
    of_client: HttpClient,
    jp_client: HttpClient,
    seasons: list[int],
    session_names: list[str],
    circuits: list[str] | None = None,
) -> Catalog:
    cat = Catalog()
    lookup = circuit_lookup()
    circuits_cfg = config.load("circuits")["circuits"]
    for season in seasons:
        cal = jolpica_calendar(jp_client, season)
        for name in session_names:
            sessions = openf1.list_sessions(of_client, season, name)
            for _, s in sessions.iterrows():
                short = s["circuit_short_name"]
                if bool(s.get("is_cancelled", False)):
                    cat.issues.append(f"{season} {short} {name}: cancelled in OpenF1, skipped")
                    continue
                slug = lookup.get(short)
                if slug is None:
                    cat.issues.append(
                        f"{season} {short} {name}: unknown circuit, add it to configs/circuits.yaml"
                    )
                    continue
                if circuits and slug not in circuits:
                    continue
                jp_id = circuits_cfg[slug]["jolpica"]
                day = s["date_start"].date()
                days_off = cal["race_date"].map(lambda d, day=day: abs((d - day).days))
                match = cal[(cal["jolpica_circuit"] == jp_id) & (days_off <= MAX_DATE_DIFF_DAYS)]
                if len(match) != 1:
                    cat.issues.append(
                        f"{season} {short} {name} ({day}): {len(match)} Jolpica matches, skipped"
                    )
                    continue
                race = match.iloc[0]
                cat.sessions.append(
                    SessionRef(
                        season=season,
                        round=int(race["round"]),
                        circuit=slug,
                        event_name=str(race["race_name"]),
                        session_name=name,
                        session_key=int(s["session_key"]),
                        meeting_key=int(s["meeting_key"]),
                        date_start=s["date_start"].isoformat(),
                    )
                )
        held = {r.round for r in cat.sessions if r.season == season}
        for _, race in cal.iterrows():
            if int(race["round"]) not in held and not circuits:
                cat.issues.append(
                    f"{season} R{race['round']:02d} {race['race_name']}: in Jolpica but no "
                    "OpenF1 session matched"
                )
    cat.sessions.sort(key=lambda r: (r.season, r.round, r.code))
    return cat
