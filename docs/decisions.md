# Decision log

Short records of choices that deviate from, or refine, `docs/PLAN.md`.

## 2026-12-21: OpenF1 replaces FastF1 as the primary data source

- **Context.** FastF1 3.10 now signs in to a Formula 1 account and requires an
  active F1 TV subscription (`"An active F1TV subscription is required."`); without
  it, no laps, telemetry or positions load.
- **Decision.** Use **OpenF1** (free tier, no authentication, data from 2023) for
  telemetry, laps, stints, pit stops, race control, weather, positions and intervals;
  **Jolpica** for calendar and results. FastF1 is not used.
- **Why.** Same upstream timing feed and sampling (~4 Hz), and anyone can reproduce
  the dataset from a clean clone without a paid subscription or sharing credentials.
- **Consequences.** OpenF1 has no `Distance` channel: we integrate speed ourselves.
  Brake is binary (0/100). DRS is always null in 2026 (abolished by the 2026 rules).
  Free tier: 3 req/s, 30 req/min, personal (non-commercial) use.

## 2026-12-21: events are keyed by circuit, not by name

The 2026 "Bahrain Grand Prix" was held at Sepang (Jolpica: "Bahrain Grand Prix in
Malaysia"); Sakhir and Jeddah 2026 were cancelled. Comparing events by name would
compare different tracks, so every event is identified by a circuit slug
(`configs/circuits.yaml`) and 2025 vs 2026 comparisons join on it.

## 2026-12-21: lap length is checked for consistency, not against the official value

- **Context.** The Phase 1 criterion asked for the median lap length within 1% of
  the official circuit length. On the full dataset the measured lap is shorter than
  the official length at every circuit, by 0.6% to 2.6%, and only 37/93 sessions
  passed. The official length is measured on the track centreline; cars drive the
  shorter racing line, and by how much depends on the layout.
- **Decision.** Check consistency instead, per circuit
  (`f1el.data.report.length_consistency`): the median lap length of every session of
  a circuit (Q and R, 2025 and 2026) within **0.5%** of each other, and the circuit
  median within **3%** of the official length.
- **Why.** What the 2025 vs 2026 comparisons need is the same distance scale at the
  same circuit, and this checks exactly that; the official length stays as a coarse
  sanity check.
- **Result.** 25/26 circuits pass, most with a spread below 0.06%. **Shanghai fails**
  (1.25%): the speed-integrated lengths agree within 0.2% between seasons, but the
  x/y path is 5368 m in 2025 and 5434 m in 2026, so OpenF1's position scale for that
  circuit differs between seasons. Distances at Shanghai are not directly comparable
  across seasons until this is aligned (open point for Phase 2).
