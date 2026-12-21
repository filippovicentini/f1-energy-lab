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
