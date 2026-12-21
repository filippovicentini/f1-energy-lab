# Dataset

Built by `uv run python -m f1el.data build --season 2025 2026`. Sources: [OpenF1](https://openf1.org)
(telemetry, timing, race control, weather) and [Jolpica](https://github.com/jolpica/jolpica-f1)
(calendar). See `docs/decisions.md` for why FastF1 is not used.

## Running the build

```bash
uv run python -m f1el.data build --season 2025 2026          # everything (~2.5 h, resumable)
uv run python -m f1el.data build --circuit monza --session Q  # a subset
uv run python -m f1el.data build --step process report --offline --force  # reprocess only
uv run python -m f1el.data build --dry-run                    # list sessions
```

- **Rate limits.** OpenF1's free tier allows 3 requests/s and 30/min. The client
  enforces both, retries on 429/5xx with backoff and honours `Retry-After`. A
  session takes ~50 requests (~1.5 min).
- **Resuming.** Files are written atomically; a session is complete when its
  `_COMPLETE` marker exists. Rerunning skips completed downloads and processed
  sessions (use `--force` to redo them).
- **Data location.** `data/` in the repository (git-ignored), or `F1EL_DATA_DIR`.

## Layout

```
data/
├── interim/catalog.json                      # sessions to build (OpenF1 x Jolpica)
├── raw/openf1/season=YYYY/event=RR_circuit/session=Q|R/
│   ├── laps.parquet, stints.parquet, pit.parquet, race_control.parquet,
│   │   weather.parquet, position.parquet, drivers.parquet, intervals.parquet (R)
│   ├── car_data/driver=N.parquet             # ~4 Hz: speed, rpm, n_gear, throttle, brake, drs
│   ├── location/driver=N.parquet             # ~4 Hz: x, y, z (decimetres)
│   └── _COMPLETE
└── processed/
    ├── laps/season=.../event=.../session=.../laps.parquet
    ├── resampled/season=.../event=.../session=.../resampled.parquet
    └── exclusions.parquet                    # one row per excluded lap, with reason
```

Events are keyed by **circuit**, not by name (the 2026 "Bahrain Grand Prix" was held
at Sepang). `RR` is the Jolpica round.

## `laps.parquet`: one row per lap

| Column | Meaning |
| --- | --- |
| `season`, `round`, `circuit`, `session` | Session key (`session` is `Q` or `R`) |
| `driver_number`, `lap_number`, `date_start`, `lap_duration`, sectors, speed traps | From OpenF1 `/laps` |
| `exclusion` | `''` = valid; otherwise the reason (see below) |
| `compound`, `stint_number`, `tyre_age` | From `/stints`; `tyre_age` in laps |
| `deleted` | Lap/time deleted by race control (track limits...) |
| `yellow_flag` | Lap overlaps a yellow or double-yellow period (any sector) |
| `track_temp`, `air_temp`, `rainfall` | Weather averaged over the lap (nearest sample if none inside) |
| `gap_ahead_s` | Race: mean interval to the car ahead during the lap (NaN for the leader or lapped cars) |
| `length_m` | Lap length on the distance grid (x/y path length) |
| `integrated_length_m`, `xy_length_m`, `speed_scale` | Speed-integrated vs x/y length and their ratio (sensor calibration diagnostic) |
| `car_max_gap_s`, `loc_max_gap_s` | Largest time without a car/position sample in the lap |
| `sentinel_samples` | Car samples with OpenF1's `104` invalid marker on throttle/brake |
| `push_ratio` | Q: lap time / driver's best valid lap. R: lap time / driver's stint median |
| `is_push` | Valid, not deleted and `push_ratio` under the threshold in `configs/data.yaml` |
| `in_traffic` | Race: `gap_ahead_s` under the traffic threshold |

### Exclusion reasons (first match wins, in this order)

| Reason | Rule |
| --- | --- |
| `no_lap_time` | No lap time or start time |
| `red_flag` | Overlaps a red flag: flag RED or a message starting "RED FLAG", until the next track GREEN or "SESSION STARTED"; in a race, until the restart lap ends |
| `safety_car` | Overlaps a safety car (DEPLOYED until the restart lap ends, or until a red flag) |
| `virtual_safety_car` | Overlaps a VSC (DEPLOYED until ENDING) |
| `race_lap_1` | First racing lap (standing start) |
| `pit_out` | OpenF1 `is_pit_out_lap` |
| `pit_in` | The lap before a pit-out lap (in qualifying it includes garage time) |
| `no_telemetry` | Fewer than two car samples inside the lap, or speed zero for the whole lap |
| `telemetry_gap` | A car-sample gap larger than `quality.max_sample_gap_s` |
| `low_location_coverage` | A position-sample gap larger than `quality.max_sample_gap_s` |
| `speed_xy_mismatch` | x/y and speed-integrated lengths differ by more than `quality.max_speed_xy_mismatch` |
| `length_outlier` | Lap length off the session median by more than `quality.max_length_deviation` |
| `schema_violation` | Resampled values outside the plausible ranges in `f1el/data/schemas.py` |

Neutralisations come before pit flags because when the safety car is routed through
the pit lane every car is flagged "pit out".

## `resampled.parquet`: valid laps on a distance grid

One row per grid point (default every 10 m, `resample.step_m`).

| Column | Meaning |
| --- | --- |
| `driver_number`, `lap_number` | Lap key (join with `laps.parquet`) |
| `distance` | Metres from the lap start (0, 10, 20, ...) |
| `lap_fraction` | `distance / lap length`, to align laps of slightly different length |
| `time` | Seconds from the lap start |
| `speed` (km/h), `rpm`, `throttle` (0-100), `x`, `y`, `z` (m) | Linear interpolation in distance |
| `n_gear`, `brake` (0/100), `drs` | Nearest real sample (no interpolation of discrete states) |
| `gap_to_sample_m`, `gap_to_sample_s` | Distance/time to the nearest real car sample: how much of the point is real data |

The full method is documented in `src/f1el/data/resample.py`. In short: distance is
the trapezoidal integral of speed, rescaled per lap to the length of the x/y path,
because speed sensors differ by up to ~1% between cars.

## Known data quirks

- **Throttle/brake `104`** marks invalid samples (seen at full throttle at 300 km/h
  with brake=104 at the same time). Treated as missing on those two channels.
- **Brake is binary** (0/100): no brake pressure.
- **DRS is always null in 2026** (DRS was abolished by the 2026 rules).
- **Speed sensors differ between cars**: on Melbourne 2026, cars 11 and 77 integrate
  to ~0.8% shorter laps than the rest. The x/y rescaling removes this from distance,
  but raw `speed` keeps the bias: compare speeds across teams with care.
- **Official circuit lengths are 0.3–2.6% longer** than the measured lap, depending
  on the circuit (centreline vs racing line, and possibly the reference values).
  The gap is stable within a circuit: Q vs R and 2025 vs 2026 agree within 0.12%
  (most within 0.06%), which is the acceptance check (`reports/data/length_check.csv`).
- **Shanghai x/y scale differs between seasons**: the x/y lap is 5368 m in 2025 and
  5434 m in 2026 (+1.2%) while the speed integrals agree within 0.2%. Distances at
  Shanghai are not comparable across seasons without an alignment.
- **Red flags are sometimes sent only as text**: "RED FLAG - RACE SUSPENDED" with a
  null `flag` (Monza 2026). Matching must be anchored: "CHEQUERED FLAG" contains
  "RED FLAG", and stewards' notes mention "RED FLAG INFRINGEMENT".
- **Some sessions have gaps at the source**:
  - 2025 Baku qualifying: OpenF1 has no laps at all (session not processed).
  - 2026 Monaco race: position data is missing for most of the race, so most laps are
    `low_location_coverage`.
  - 2026 Hungary race: ~77% of position samples repeat the previous x/y (stale
    positions), so the x/y path is ~13% short and most laps are `speed_xy_mismatch`.
- **x/y/z are in decimetres** in OpenF1; converted to metres in the processed data.
