# Findings v1: energy heuristics, 2025 vs 2026

Phase 2 of F1 Energy Lab. Data: OpenF1 telemetry (non-commercial use), 2025 and 2026
qualifying and races, resampled to 10 m (`docs/data.md`). Method and code:
`notebooks/02_energy_heuristics.ipynb`, `python -m f1el.analysis`, thresholds in
`configs/heuristics.yaml`. Tables and figures: `reports/phase2/`.

**Read this first.** OpenF1 has no battery state, no MGU-K power and no active-aero
state. Everything below is inferred from speed, throttle, brake and position at
~4 Hz. "Measured" means the number follows directly from that data with the stated
definitions; "hypothesis" means an explanation the data is consistent with but does
not prove.

## Scope

- 21 circuits raced in both seasons. Comparisons use **dry push laps**: slick tyres,
  qualifying laps within 2% of the driver's best, race laps within 1% of the stint
  median (representative race pace, not attack laps).
- Qualifying: 18 circuits with dry push laps in both seasons (2025 Baku has no laps
  in OpenF1; 2025 Las Vegas and 2026 Interlagos qualifying were wet).
- Races: 19 circuits (2026 Monaco and Hungary left out: degraded position data).
  2025 Albert Park and Silverstone were mostly wet: only 61 and 108 dry laps.
- 2026 distances are mapped onto the 2025 lap by matching corners, so profiles and
  corner numbers line up (this also absorbs the different x/y scale at Shanghai).

## Definitions

| Event | Rule |
| --- | --- |
| Lift-and-coast | throttle <= 5%, no brake, >= 0.4 s, above 120 km/h, ending within 120 m of a braking point or corner |
| Clipping, speed falling ("derate") | full throttle (>= 98% over the whole 50 m smoothing window) on a straight above 200 km/h, slope-corrected acceleration <= -0.2 m/s^2 for >= 30 m |
| Plateau | same, acceleration < 0.5 m/s^2 (includes derate) |
| Recharge proxy | metres braking + metres at partial throttle (5-95%) |

## Measured

Medians over circuits of the per-circuit push-lap means.

| Metric | Q 2025 | Q 2026 | R 2025 | R 2026 |
| --- | ---: | ---: | ---: | ---: |
| Lap time (s), median delta 2026 - 2025 | | +2.5 | | +2.0 |
| Clipping, speed falling (m/lap) | 17 | 596 | 87 | 367 |
| Plateau at full throttle (m/lap) | 197 | 832 | 333 | 683 |
| Lift-and-coast (m/lap) | 5 | 12 | 19 | 21 |
| Full throttle (m/lap) | 3508 | 3361 | 3194 | 3161 |
| Partial throttle (m/lap) | 768 | 943 | 1032 | 1085 |
| Braking (m/lap) | 679 | 676 | 815 | 795 |

1. **2026 cars lose speed at full throttle far more than 2025 cars.** In qualifying
   the distance with the speed falling at full throttle grows at 17 of 18 circuits,
   from a median of 17 to 596 m/lap; the speed lost in those stretches reaches
   126 km/h per lap at Spa and 95 at Suzuka (sum over the stretches of a lap). The
   only exception is Monaco (zero in both seasons). In races it grows at 17 of 19.
   Example: on the fastest 2026 Monza qualifying lap the speed falls from 342 to
   336 km/h before the first chicane and stays flat near 305 km/h on the next
   straight with the throttle at 100%; in 2025 the same straight is still
   accelerating to 328 km/h (`reports/phase2/figures/monza_Q_speed.png`).
2. **Where it happens depends on the circuit.** Most at Spa (1609 m/lap in Q),
   Suzuka, Silverstone, Miami; little at Monaco, Singapore, Hungary, Mexico City.
   On the four deep-dive circuits it sits on the long straights, mostly in their
   second half (`*_Q_derate_map.png`; not yet quantified on all circuits).
3. **It is not new in 2026, but it was rare in 2025.** In 2025 qualifying it is
   above 200 m/lap only at Spa (347), Silverstone (490), Suzuka (224) and Losail
   (206). 2025 races show more than 2025 qualifying (87 vs 17 m/lap median).
4. **Lift-and-coast in qualifying appears at a few circuits.** 2025 qualifying is
   near zero (median 5 m/lap, max 16), as expected for a push lap. In 2026 it rises
   at all 18 circuits, but strongly only at Suzuka (126 m/lap), Albert Park (87),
   Silverstone (42) and Shanghai (30). In races the change is small (median 19 to
   21 m/lap) except Suzuka (32 to 94), Albert Park and Silverstone.
5. **High-speed corners are slower in 2026, slow corners are not.** Corner minimum
   speed, qualifying, median change by 2025 corner speed: below 100 km/h -1.5 km/h
   (37 corners), 100-150 km/h -5.2 (47), 150-200 km/h -13.0 (31), above 200 km/h
   -20.6 (13). Every corner above 150 km/h is slower (`all_Q_corner_speed.png`).
6. **Top speed per lap is unchanged in qualifying, higher in races; speed at the
   end of the straights is lower.** Median lap vmax: Q 327.5 vs 328.8 km/h, R 316.7
   vs 324.0. Straight-end speed (max on each straight): median -8.4 km/h in Q,
   -3.1 in R. The 2026 peak comes earlier on the straight and is then lost.
7. **More partial throttle in 2026, the same braking.** Partial-throttle distance
   rises at 17 of 18 circuits in qualifying (+142 m/lap median); braking distance
   does not change (-3 m/lap).
8. **Power units differ (2026, relative to the circuit mean, median over
   circuits).** Speed-falling distance, Q: Honda +40 m/lap, Audi +15, Ferrari +4,
   Red Bull Ford -9, Mercedes -19. Lap time, Q: Honda +1.3 s, Mercedes -0.5,
   Red Bull Ford -0.5. Honda has fewer push laps (11 circuits): its cars were often
   out early in qualifying.

## Hypotheses

- **H1. Speed falling at full throttle is the power unit running out of deployable
  energy** (MGU-K power ramped down before the end of the straight), not drag: on
  the flat, drag cannot slow a car whose power is unchanged, and the slope is
  corrected for. Consistent with findings 1-3. Not proven: the 2026 active aero
  (not in OpenF1) also changes drag along a straight, and an automatic power
  reduction by the rules would look the same.
- **H2. Lift-and-coast in 2026 qualifying is energy harvesting before the long
  straights**, concentrated where the energy deficit is largest (Suzuka, Albert
  Park, Silverstone). The alternative is a driving style for the 2026 car balance.
  Testable: lift-and-coast should be followed by less speed falling on the next
  straight, lap by lap.
- **H3. The extra partial throttle is harvesting through the power unit** (the
  driver keeps a part throttle while the MGU-K charges), since braking distance is
  unchanged. Alternative: the 2026 cars have less grip and need more modulation.
- **H4. Slower high-speed corners come from less downforce** in the 2026 rules,
  not from energy: low-speed corners, where mechanical grip dominates, barely change.
- **H5. Power units manage energy differently.** Mercedes clips least and is
  fastest, Honda clips most and is slowest. Car performance, drivers and race
  situations are mixed in: this needs the Phase 3-5 models to separate.
- **H6. 2025 already had energy limits in the race.** More speed-falling in 2025
  races than 2025 qualifying is consistent with drivers saving energy over a stint.

## Caveats

- **Speed sensors** differ by up to ~1% between cars (`docs/data.md`); event
  detection uses one car at a time, but absolute speed comparisons across teams
  carry that bias.
- **Sampling**: ~4 Hz, i.e. a sample every 20-25 m at 300 km/h; events shorter than
  ~30 m are not resolved, and the acceleration is smoothed over 50 m.
- **DRS (2025)**: open on some straights in qualifying; it raises 2025 top speeds and
  can hide clipping. 2026 has no DRS but active aero, not in the data.
- **Slipstream and traffic** in races change the acceleration on the straights; race
  numbers are noisier than qualifying.
- **Thresholds are first guesses** (`configs/heuristics.yaml`), checked on single laps
  by eye (notebook section 2) but not tuned systematically.
- FIA regulation values are not used here; they come in Phase 4
  (`configs/regs_2026.yaml`).

## Open points for the next phases

- Test H2 lap by lap: lift-and-coast before a straight vs speed falling on it.
- Separate the race "attack" laps (push ratio below 1) from management laps.
- Model the power needed on a straight (drag, mass, slope) to turn "speed falling"
  into an estimate of the power deficit, with uncertainty (Phase 4 simulator).
- Verify `configs/circuits.yaml` lengths and `configs/teams.yaml` suppliers.
