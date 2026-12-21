# Phase 1 dataset report

- Sessions in catalog: **4**; processed: **4**; with errors: **0**
- Laps: **2598**, valid: **1605**, push: **1273**
- Lap-length check (median valid lap within 1% of official): **4/4** sessions pass

## Valid laps per event

|   season |   round | circuit     |   Q |   R |
|---------:|--------:|:------------|----:|----:|
|     2025 |       1 | albert_park | 104 | 521 |
|     2026 |       1 | albert_park | 164 | 816 |

## Lap length vs official circuit length

|   season |   round | circuit     | session   |   valid |   length_median_m |   length_ref_m | length_err   |   speed_scale_median | length_ok   |
|---------:|--------:|:------------|:----------|--------:|------------------:|---------------:|:-------------|---------------------:|:------------|
|     2025 |       1 | albert_park | Q         |     104 |              5235 |           5278 | -0.81%       |                1.001 | True        |
|     2025 |       1 | albert_park | R         |     521 |              5236 |           5278 | -0.79%       |                1     | True        |
|     2026 |       1 | albert_park | Q         |     164 |              5237 |           5278 | -0.78%       |                1     | True        |
|     2026 |       1 | albert_park | R         |     816 |              5236 |           5278 | -0.79%       |                1.003 | True        |

## Exclusions (all sessions)

| exclusion          |   laps |
|:-------------------|-------:|
| valid              |   1605 |
| safety_car         |    380 |
| pit_out            |    211 |
| pit_in             |    149 |
| virtual_safety_car |    118 |
| no_lap_time        |     64 |
| red_flag           |     26 |
| speed_xy_mismatch  |     24 |
| race_lap_1         |     20 |
| length_outlier     |      1 |

## Catalog issues and errors

- 2026 Sakhir Qualifying: cancelled in OpenF1, skipped
- 2026 Jeddah Qualifying: cancelled in OpenF1, skipped
- 2026 Sakhir Race: cancelled in OpenF1, skipped
- 2026 Jeddah Race: cancelled in OpenF1, skipped

![label distributions](label_distributions.png)
