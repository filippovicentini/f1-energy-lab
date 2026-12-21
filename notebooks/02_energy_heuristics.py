# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Phase 2: track segmentation and energy heuristics
#
# 2025 vs 2026 on every circuit raced in both seasons, from OpenF1 telemetry
# (speed, throttle, brake, gear, position at ~4 Hz, resampled to 10 m).
#
# The heuristics are **proxies**: OpenF1 has no battery state and no MGU-K power.
#
# - **Lift-and-coast**: throttle <= 5%, no brake, >= 0.4 s above 120 km/h, ending
#   close to a braking point or corner.
# - **Clipping, speed falling** ("derate"): full throttle on a straight above
#   200 km/h while the slope-corrected acceleration is <= -0.2 m/s^2. Drag alone
#   cannot slow a car at full power on the flat.
# - **Plateau**: same, acceleration < 0.5 m/s^2. Ambiguous (drag near top speed).
# - **Recharge proxy**: metres braking or at partial throttle.
#
# Comparisons use **dry push laps** only: slicks, qualifying laps within 2% of the
# driver's best, race laps within 1% of the stint median. Thresholds:
# `configs/heuristics.yaml`. Regenerate everything with `python -m f1el.analysis`.

# %%
import pandas as pd
import plotly.io as pio
from IPython.display import Markdown, display

from f1el import config
from f1el.analysis import compare as cmp
from f1el.analysis import heuristics as h
from f1el.analysis import io
from f1el.analysis.__main__ import OUT, corner_table, load_map, straight_table
from f1el.track.segment import build_track_map
from f1el.viz import figures as fg

pio.renderers.default = "png"  # static images keep the notebook small; HTML in reports/
pio.renderers["png"].width = 1100
pd.set_option("display.precision", 1)

DERIVED = config.data_dir() / "derived" / "phase2"
if not (DERIVED / "laps.parquet").exists():
    cmp.run()
laps = pd.read_parquet(DERIVED / "laps.parquet")
profiles = pd.read_parquet(DERIVED / "profiles.parquet")
corners = corner_table(pd.read_parquet(DERIVED / "corners.parquet"))
straights = straight_table(pd.read_parquet(DERIVED / "straights.parquet"))
summary = cmp.summarise(laps, ["circuit", "session", "season"])
delta = cmp.delta_table(summary, ["circuit", "session", "season"])
DEEP = config.load("heuristics")["report"]["deep_dive"]

# %% [markdown]
# ## 1. Data used
#
# Dry push laps per circuit, season and session. Missing cells: 2025 Baku Q (no laps
# in OpenF1), wet qualifying (2025 Las Vegas, 2026 Interlagos), and the 2026 Monaco
# and Hungary races (degraded position data, < 300 valid laps).

# %%
counts = summary.pivot_table(
    index="circuit", columns=["session", "season"], values="laps", fill_value=0
).astype(int)
counts

# %% [markdown]
# ## 2. Sanity checks
#
# **Lift-and-coast in 2025 qualifying should be close to zero**: in a push lap with
# a 2025 power unit there is no reason to coast.

# %%
q = summary[summary["session"] == "Q"].pivot(
    index="circuit", columns="season", values="lift_and_coast_m"
)
display(q.describe().T)
display(Markdown(f"2025 Q median: **{q[2025].median():.1f} m/lap**, max {q[2025].max():.1f}."))

# %% [markdown]
# **One lap, by eye.** The fastest 2026 Monza qualifying lap with the detected events
# shaded: the speed falls on the main straight and stays flat on the second one with
# the throttle at 100%.

# %%
ref = io.find(2026, "monza", "Q")
l26, r26 = io.load(ref)
l26["use"] = cmp.usable(l26)
tm = build_track_map(r26, l26.assign(is_push=l26["use"]), "monza", 2026)
df, ev, _ = h.analyse_session(r26, tm)
best = l26[l26["use"]].sort_values("lap_duration").iloc[0]
key = (df["driver_number"] == best["driver_number"]) & (df["lap_number"] == best["lap_number"])
evk = ev[
    (ev["driver_number"] == best["driver_number"]) & (ev["lap_number"] == best["lap_number"])
]
fg.lap_trace(
    df[key], evk, f"Monza 2026 Q, {best['driver']} {best['lap_duration']:.3f} s: detected events"
).show()
evk[["kind", "start_m", "end_m", "length_m", "v_start", "v_end"]].round(1)

# %% [markdown]
# ## 3. Deep dive: Monza, Spa, Suzuka, Albert Park
#
# Speed profiles on the 2025 lap distance (2026 aligned on the corners), median and
# 25-75% band of dry push laps. Grey: full-throttle straights.

# %%
for c in DEEP:
    m = load_map(c, cmp.REF_SEASON)
    fg.speed_profile(profiles, m, c, "Q").show()

# %% [markdown]
# Where the speed falls at full throttle (share of qualifying push laps).

# %%
for c in DEEP:
    m = load_map(c, cmp.REF_SEASON)
    fg.event_map(profiles, m, c, "Q", "derate").show()

# %% [markdown]
# Where drivers lift and coast (share of qualifying push laps).

# %%
for c in DEEP:
    m = load_map(c, cmp.REF_SEASON)
    fg.event_map(profiles, m, c, "Q", "lift_and_coast").show()

# %% [markdown]
# Race (representative laps): the same profile on Sunday.

# %%
for c in DEEP:
    m = load_map(c, cmp.REF_SEASON)
    fg.speed_profile(profiles, m, c, "R").show()

# %%
cols = [
    "lap_duration",
    "lift_and_coast_m",
    "derate_m",
    "derate_dv",
    "plateau_m",
    "full_throttle_m",
    "recharge_m",
    "vmax",
]
summary[summary["circuit"].isin(DEEP)].set_index(["circuit", "session", "season"])[cols]

# %% [markdown]
# ## 4. All circuits

# %%
for s in ("Q", "R"):
    ds = delta[delta["session"] == s]
    fg.circuit_dumbbell(ds, "derate_m", f"clipping, speed falling (m/lap, {s})").show()
    fg.circuit_dumbbell(ds, "lift_and_coast_m", f"lift-and-coast (m/lap, {s})").show()

# %%
med = delta.groupby("session")[
    [f"{k}_{s}" for k in cols for s in ("2025", "2026")]
].median()
med.T.rename_axis("median over circuits")

# %% [markdown]
# **Corner and straight speeds.** Minimum speed at each corner (2025 numbering) and
# maximum speed on each straight, median of dry qualifying push laps.

# %%
cq = corners[corners["session"] == "Q"]
fg.corner_speed_change(cq).show()
bands = pd.cut(cq["v2025"], [0, 100, 150, 200, 400], labels=["<100", "100-150", "150-200", ">200"])
cq.groupby(bands, observed=True)["delta"].describe()

# %%
sq = straights[straights["session"] == "Q"]
sq["delta"].describe()

# %% [markdown]
# **By power unit (2026).** Each supplier's push-lap mean minus the circuit mean, then
# the median over circuits. Car performance and driver are mixed in: a hypothesis
# generator, not a ranking of power units.

# %%
pu = cmp.summarise(laps, ["circuit", "session", "season", "power_unit"])
x = pu[(pu["season"] == 2026) & (pu["laps"] >= 5)].copy()
for k in ("derate_m", "lift_and_coast_m", "lap_duration"):
    x[f"{k}_vs_circuit"] = x[k] - x.groupby(["circuit", "session"])[k].transform("mean")
x.groupby(["session", "power_unit"]).agg(
    circuits=("circuit", "nunique"),
    derate_vs_circuit=("derate_m_vs_circuit", "median"),
    lift_and_coast_vs_circuit=("lift_and_coast_m_vs_circuit", "median"),
    lap_time_vs_circuit=("lap_duration_vs_circuit", "median"),
)

# %% [markdown]
# Observations, separated into what is measured and what is a hypothesis:
# `reports/findings_v1.md`. Interactive figures: `reports/phase2/figures/*.html`.

# %%
print(OUT)
