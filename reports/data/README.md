# Phase 1 dataset report

- Sessions in catalog: **94**; processed: **93**; with errors: **1**
- Laps: **67979**, valid: **48417**, push: **41107**
- Lap-length check (session medians of a circuit within 0.5% of each other, circuit within 3% of official): **25/26** circuits pass (0 with a single session, official check only)

## Valid laps per event

|   season |   round | circuit       |   Q |    R |
|---------:|--------:|:--------------|----:|-----:|
|     2025 |       1 | albert_park   | 104 |  521 |
|     2025 |       2 | shanghai      | 129 |  996 |
|     2025 |       3 | suzuka        | 109 |  997 |
|     2025 |       4 | bahrain       |  93 |  938 |
|     2025 |       5 | jeddah        | 111 |  792 |
|     2025 |       6 | miami         | 112 |  465 |
|     2025 |       7 | imola         |  93 |  943 |
|     2025 |       8 | monaco        | 252 | 1271 |
|     2025 |       9 | catalunya     |  89 |  973 |
|     2025 |      10 | villeneuve    | 186 | 1157 |
|     2025 |      11 | red_bull_ring | 114 |  994 |
|     2025 |      12 | silverstone   | 115 |  486 |
|     2025 |      13 | spa           | 101 |  805 |
|     2025 |      14 | hungaroring   | 103 | 1289 |
|     2025 |      15 | zandvoort     | 100 |  988 |
|     2025 |      16 | monza         | 122 |  907 |
|     2025 |      17 | baku          |   0 |  836 |
|     2025 |      18 | marina_bay    | 116 | 1161 |
|     2025 |      19 | americas      | 104 |  964 |
|     2025 |      20 | rodriguez     | 120 | 1157 |
|     2025 |      21 | interlagos    | 122 | 1033 |
|     2025 |      22 | vegas         | 275 |  757 |
|     2025 |      23 | losail        | 169 |  903 |
|     2025 |      24 | yas_marina    | 112 | 1076 |
|     2026 |       1 | albert_park   | 164 |  816 |
|     2026 |       2 | shanghai      |  88 |  631 |
|     2026 |       3 | suzuka        | 127 |  766 |
|     2026 |       4 | miami         | 122 |  817 |
|     2026 |       5 | villeneuve    | 273 | 1038 |
|     2026 |       6 | monaco        | 288 |   57 |
|     2026 |       7 | catalunya     |  91 | 1039 |
|     2026 |       8 | red_bull_ring |  97 | 1169 |
|     2026 |       9 | silverstone   | 111 |  860 |
|     2026 |      10 | spa           | 102 |  686 |
|     2026 |      11 | hungaroring   | 114 |  105 |
|     2026 |      12 | zandvoort     | 179 | 1098 |
|     2026 |      13 | monza         | 102 |  813 |
|     2026 |      14 | madring       | 141 | 1014 |
|     2026 |      15 | baku          | 247 |  771 |
|     2026 |      16 | sepang        |  92 |  679 |
|     2026 |      17 | marina_bay    | 168 | 1077 |
|     2026 |      18 | americas      | 111 | 1004 |
|     2026 |      19 | rodriguez     | 160 | 1058 |
|     2026 |      20 | interlagos    | 264 | 1286 |
|     2026 |      21 | vegas         | 258 |  791 |
|     2026 |      22 | losail        | 105 |  977 |
|     2026 |      23 | yas_marina    |  97 | 1004 |

## Lap-length check per circuit

| circuit       |   sessions |   length_median_m | spread   | official_err   | consistent   | official_ok   | ok    |
|:--------------|-----------:|------------------:|:---------|:---------------|:-------------|:--------------|:------|
| albert_park   |          4 |              5236 | 0.03%    | -0.79%         | True         | True          | True  |
| americas      |          4 |              5416 | 0.05%    | -1.75%         | True         | True          | True  |
| bahrain       |          2 |              5335 | 0.01%    | -1.42%         | True         | True          | True  |
| baku          |          3 |              5954 | 0.0%     | -0.82%         | True         | True          | True  |
| catalunya     |          4 |              4606 | 0.03%    | -1.1%          | True         | True          | True  |
| hungaroring   |          4 |              4321 | 0.06%    | -1.37%         | True         | True          | True  |
| imola         |          2 |              4862 | 0.05%    | -0.96%         | True         | True          | True  |
| interlagos    |          4 |              4227 | 0.02%    | -1.91%         | True         | True          | True  |
| jeddah        |          2 |              6103 | 0.02%    | -1.15%         | True         | True          | True  |
| losail        |          4 |              5380 | 0.03%    | -0.71%         | True         | True          | True  |
| madring       |          2 |              5332 | 0.03%    | -2.6%          | True         | True          | True  |
| marina_bay    |          4 |              4857 | 0.02%    | -1.68%         | True         | True          | True  |
| miami         |          4 |              5343 | 0.03%    | -1.28%         | True         | True          | True  |
| monaco        |          4 |              3267 | 0.02%    | -2.1%          | True         | True          | True  |
| monza         |          4 |              5757 | 0.02%    | -0.62%         | True         | True          | True  |
| red_bull_ring |          4 |              4287 | 0.12%    | -0.72%         | True         | True          | True  |
| rodriguez     |          4 |              4241 | 0.02%    | -1.46%         | True         | True          | True  |
| sepang        |          2 |              5489 | 0.01%    | -0.97%         | True         | True          | True  |
| shanghai      |          4 |              5401 | 1.25%    | -0.92%         | False        | True          | False |
| silverstone   |          4 |              5821 | 0.04%    | -1.19%         | True         | True          | True  |
| spa           |          4 |              6943 | 0.02%    | -0.88%         | True         | True          | True  |
| suzuka        |          4 |              5764 | 0.02%    | -0.74%         | True         | True          | True  |
| vegas         |          4 |              6151 | 0.04%    | -0.81%         | True         | True          | True  |
| villeneuve    |          4 |              4310 | 0.02%    | -1.17%         | True         | True          | True  |
| yas_marina    |          4 |              5225 | 0.04%    | -1.07%         | True         | True          | True  |
| zandvoort     |          4 |              4207 | 0.06%    | -1.23%         | True         | True          | True  |

## Lap length per session

|   season |   round | circuit       | session   |   valid |   length_median_m |   length_ref_m | length_err   |   speed_scale_median |
|---------:|--------:|:--------------|:----------|--------:|------------------:|---------------:|:-------------|---------------------:|
|     2025 |       1 | albert_park   | Q         |     104 |              5235 |           5278 | -0.81%       |               1.001  |
|     2025 |       1 | albert_park   | R         |     521 |              5236 |           5278 | -0.79%       |               1      |
|     2025 |       2 | shanghai      | Q         |     129 |              5368 |           5451 | -1.52%       |               0.9954 |
|     2025 |       2 | shanghai      | R         |     996 |              5367 |           5451 | -1.54%       |               0.9984 |
|     2025 |       3 | suzuka        | Q         |     109 |              5764 |           5807 | -0.74%       |               0.9975 |
|     2025 |       3 | suzuka        | R         |     997 |              5764 |           5807 | -0.73%       |               0.9987 |
|     2025 |       4 | bahrain       | Q         |      93 |              5335 |           5412 | -1.42%       |               0.9938 |
|     2025 |       4 | bahrain       | R         |     938 |              5335 |           5412 | -1.43%       |               0.996  |
|     2025 |       5 | jeddah        | Q         |     111 |              6102 |           6174 | -1.16%       |               0.9986 |
|     2025 |       5 | jeddah        | R         |     792 |              6104 |           6174 | -1.14%       |               1.002  |
|     2025 |       6 | miami         | Q         |     112 |              5343 |           5412 | -1.28%       |               0.9998 |
|     2025 |       6 | miami         | R         |     465 |              5342 |           5412 | -1.29%       |               1.001  |
|     2025 |       7 | imola         | Q         |      93 |              4861 |           4909 | -0.98%       |               0.9955 |
|     2025 |       7 | imola         | R         |     943 |              4863 |           4909 | -0.94%       |               0.998  |
|     2025 |       8 | monaco        | Q         |     252 |              3267 |           3337 | -2.1%        |               0.9943 |
|     2025 |       8 | monaco        | R         |    1271 |              3267 |           3337 | -2.11%       |               0.9952 |
|     2025 |       9 | catalunya     | Q         |      89 |              4605 |           4657 | -1.11%       |               0.9932 |
|     2025 |       9 | catalunya     | R         |     973 |              4606 |           4657 | -1.09%       |               0.9964 |
|     2025 |      10 | villeneuve    | Q         |     186 |              4310 |           4361 | -1.17%       |               0.9964 |
|     2025 |      10 | villeneuve    | R         |    1157 |              4310 |           4361 | -1.18%       |               0.9992 |
|     2025 |      11 | red_bull_ring | Q         |     114 |              4286 |           4318 | -0.75%       |               0.997  |
|     2025 |      11 | red_bull_ring | R         |     994 |              4288 |           4318 | -0.7%        |               0.999  |
|     2025 |      12 | silverstone   | Q         |     115 |              5820 |           5891 | -1.21%       |               0.9989 |
|     2025 |      12 | silverstone   | R         |     486 |              5822 |           5891 | -1.18%       |               0.9982 |
|     2025 |      13 | spa           | Q         |     101 |              6943 |           7004 | -0.87%       |               0.9994 |
|     2025 |      13 | spa           | R         |     805 |              6942 |           7004 | -0.89%       |               1.001  |
|     2025 |      14 | hungaroring   | Q         |     103 |              4319 |           4381 | -1.42%       |               0.9939 |
|     2025 |      14 | hungaroring   | R         |    1289 |              4321 |           4381 | -1.37%       |               0.9963 |
|     2025 |      15 | zandvoort     | Q         |     100 |              4206 |           4259 | -1.24%       |               0.9921 |
|     2025 |      15 | zandvoort     | R         |     988 |              4206 |           4259 | -1.25%       |               0.9949 |
|     2025 |      16 | monza         | Q         |     122 |              5757 |           5793 | -0.63%       |               0.9998 |
|     2025 |      16 | monza         | R         |     907 |              5757 |           5793 | -0.62%       |               1.003  |
|     2025 |      17 | baku          | Q         |       0 |               nan |           6003 | nan          |             nan      |
|     2025 |      17 | baku          | R         |     836 |              5954 |           6003 | -0.82%       |               1.003  |
|     2025 |      18 | marina_bay    | Q         |     116 |              4856 |           4940 | -1.69%       |               0.9932 |
|     2025 |      18 | marina_bay    | R         |    1161 |              4857 |           4940 | -1.67%       |               0.9963 |
|     2025 |      19 | americas      | Q         |     104 |              5415 |           5513 | -1.78%       |               0.9944 |
|     2025 |      19 | americas      | R         |     964 |              5418 |           5513 | -1.73%       |               0.9964 |
|     2025 |      20 | rodriguez     | Q         |     120 |              4242 |           4304 | -1.45%       |               0.9992 |
|     2025 |      20 | rodriguez     | R         |    1157 |              4241 |           4304 | -1.47%       |               1.001  |
|     2025 |      21 | interlagos    | Q         |     122 |              4227 |           4309 | -1.89%       |               0.9967 |
|     2025 |      21 | interlagos    | R         |    1033 |              4227 |           4309 | -1.91%       |               0.9986 |
|     2025 |      22 | vegas         | Q         |     275 |              6151 |           6201 | -0.81%       |               0.9992 |
|     2025 |      22 | vegas         | R         |     757 |              6149 |           6201 | -0.83%       |               1.002  |
|     2025 |      23 | losail        | Q         |     169 |              5380 |           5419 | -0.71%       |               0.9995 |
|     2025 |      23 | losail        | R         |     903 |              5380 |           5419 | -0.71%       |               1.002  |
|     2025 |      24 | yas_marina    | Q         |     112 |              5224 |           5281 | -1.07%       |               0.9988 |
|     2025 |      24 | yas_marina    | R         |    1076 |              5225 |           5281 | -1.06%       |               1.002  |
|     2026 |       1 | albert_park   | Q         |     164 |              5237 |           5278 | -0.78%       |               1      |
|     2026 |       1 | albert_park   | R         |     816 |              5236 |           5278 | -0.79%       |               1.003  |
|     2026 |       2 | shanghai      | Q         |      88 |              5434 |           5451 | -0.32%       |               1.005  |
|     2026 |       2 | shanghai      | R         |     631 |              5434 |           5451 | -0.3%        |               1.007  |
|     2026 |       3 | suzuka        | Q         |     127 |              5763 |           5807 | -0.75%       |               0.9993 |
|     2026 |       3 | suzuka        | R         |     766 |              5765 |           5807 | -0.73%       |               1      |
|     2026 |       4 | miami         | Q         |     122 |              5344 |           5412 | -1.26%       |               1.001  |
|     2026 |       4 | miami         | R         |     817 |              5342 |           5412 | -1.29%       |               1.001  |
|     2026 |       5 | villeneuve    | Q         |     273 |              4310 |           4361 | -1.16%       |               0.9964 |
|     2026 |       5 | villeneuve    | R         |    1038 |              4310 |           4361 | -1.18%       |               0.9974 |
|     2026 |       6 | monaco        | Q         |     288 |              3267 |           3337 | -2.09%       |               0.9958 |
|     2026 |       6 | monaco        | R         |      57 |              3267 |           3337 | -2.1%        |               0.9957 |
|     2026 |       7 | catalunya     | Q         |      91 |              4605 |           4657 | -1.11%       |               0.993  |
|     2026 |       7 | catalunya     | R         |    1039 |              4607 |           4657 | -1.08%       |               0.9954 |
|     2026 |       8 | red_bull_ring | Q         |      97 |              4283 |           4318 | -0.81%       |               0.9983 |
|     2026 |       8 | red_bull_ring | R         |    1169 |              4288 |           4318 | -0.69%       |               1.001  |
|     2026 |       9 | silverstone   | Q         |     111 |              5820 |           5891 | -1.21%       |               0.9985 |
|     2026 |       9 | silverstone   | R         |     860 |              5822 |           5891 | -1.18%       |               1.001  |
|     2026 |      10 | spa           | Q         |     102 |              6943 |           7004 | -0.87%       |               0.9989 |
|     2026 |      10 | spa           | R         |     686 |              6943 |           7004 | -0.88%       |               1.001  |
|     2026 |      11 | hungaroring   | Q         |     114 |              4321 |           4381 | -1.37%       |               0.9947 |
|     2026 |      11 | hungaroring   | R         |     105 |              4321 |           4381 | -1.36%       |               0.9978 |
|     2026 |      12 | zandvoort     | Q         |     179 |              4208 |           4259 | -1.19%       |               0.9936 |
|     2026 |      12 | zandvoort     | R         |    1098 |              4207 |           4259 | -1.22%       |               0.9958 |
|     2026 |      13 | monza         | Q         |     102 |              5756 |           5793 | -0.64%       |               0.9982 |
|     2026 |      13 | monza         | R         |     813 |              5757 |           5793 | -0.62%       |               0.9999 |
|     2026 |      14 | madring       | Q         |     141 |              5331 |           5474 | -2.62%       |               0.9977 |
|     2026 |      14 | madring       | R         |    1014 |              5332 |           5474 | -2.59%       |               0.9998 |
|     2026 |      15 | baku          | Q         |     247 |              5954 |           6003 | -0.82%       |               0.9997 |
|     2026 |      15 | baku          | R         |     771 |              5954 |           6003 | -0.82%       |               1.002  |
|     2026 |      16 | sepang        | Q         |      92 |              5489 |           5543 | -0.98%       |               1.002  |
|     2026 |      16 | sepang        | R         |     679 |              5489 |           5543 | -0.97%       |               1.003  |
|     2026 |      17 | marina_bay    | Q         |     168 |              4857 |           4940 | -1.68%       |               0.9949 |
|     2026 |      17 | marina_bay    | R         |    1077 |              4857 |           4940 | -1.68%       |               0.9967 |
|     2026 |      18 | americas      | Q         |     111 |              5415 |           5513 | -1.78%       |               0.9948 |
|     2026 |      18 | americas      | R         |    1004 |              5418 |           5513 | -1.73%       |               0.9965 |
|     2026 |      19 | rodriguez     | Q         |     160 |              4241 |           4304 | -1.46%       |               1      |
|     2026 |      19 | rodriguez     | R         |    1058 |              4241 |           4304 | -1.47%       |               1.002  |
|     2026 |      20 | interlagos    | Q         |     264 |              4227 |           4309 | -1.9%        |               0.9967 |
|     2026 |      20 | interlagos    | R         |    1286 |              4227 |           4309 | -1.91%       |               0.9974 |
|     2026 |      21 | vegas         | Q         |     258 |              6151 |           6201 | -0.8%        |               0.9974 |
|     2026 |      21 | vegas         | R         |     791 |              6152 |           6201 | -0.8%        |               0.9987 |
|     2026 |      22 | losail        | Q         |     105 |              5380 |           5419 | -0.73%       |               0.999  |
|     2026 |      22 | losail        | R         |     977 |              5381 |           5419 | -0.7%        |               1.001  |
|     2026 |      23 | yas_marina    | Q         |      97 |              5223 |           5281 | -1.1%        |               0.9997 |
|     2026 |      23 | yas_marina    | R         |    1004 |              5225 |           5281 | -1.06%       |               1.002  |

## Exclusions (all sessions)

| exclusion             |   laps |
|:----------------------|-------:|
| valid                 |  48417 |
| pit_out               |   4486 |
| pit_in                |   4244 |
| safety_car            |   3182 |
| speed_xy_mismatch     |   1935 |
| no_lap_time           |   1575 |
| virtual_safety_car    |   1546 |
| low_location_coverage |   1157 |
| race_lap_1            |    812 |
| red_flag              |    469 |
| telemetry_gap         |    105 |
| length_outlier        |     32 |
| no_telemetry          |     16 |
| schema_violation      |      3 |

## Catalog issues and errors

- 2026 Sakhir Qualifying: cancelled in OpenF1, skipped
- 2026 Jeddah Qualifying: cancelled in OpenF1, skipped
- 2026 Sakhir Race: cancelled in OpenF1, skipped
- 2026 Jeddah Race: cancelled in OpenF1, skipped
- 2025 R17 baku Q: process: ValueError('2025 R17 baku Q: no laps in OpenF1')

![label distributions](label_distributions.png)
