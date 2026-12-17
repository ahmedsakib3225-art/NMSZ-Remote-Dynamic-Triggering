#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 03:26:14 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from obspy.geodetics import gps2dist_azimuth

# =====================================================
# 1. PROJECT DIRECTORIES
# =====================================================

PROJECT = Path(
    "/Users/asakib/Documents/First Semester/"
    "Global Seismology/Project"
)

DATA = PROJECT / "data"
FIGURES = PROJECT / "figures"
RESULTS = PROJECT / "results"

FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# =====================================================
# 2. LOAD USGS EARTHQUAKE CATALOG
# =====================================================

catalog_file = DATA / "NMSZ_2008_2013_USGS.csv"

df = pd.read_csv(catalog_file)

df["time"] = pd.to_datetime(
    df["time"], utc=True, errors="coerce"
)

for col in ["mag", "latitude", "longitude", "depth"]:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

df = df.dropna(
    subset=["time", "mag", "latitude", "longitude"]
).sort_values("time").copy()

print("==========================================")
print("MAULE EARTHQUAKE TIMING AND CLUSTERING")
print("==========================================")
print("Total catalog earthquakes:", len(df))

# =====================================================
# 3. MAULE EVENT AND ARRIVAL TIMES
# =====================================================

origin = pd.Timestamp(
    "2010-02-27 06:34:11", tz="UTC"
)

event_lat = -36.122
event_lon = -72.898

# Approximate center of New Madrid study region
nmsz_lat = 36.5
nmsz_lon = -89.75

distance_m, _, _ = gps2dist_azimuth(
    event_lat, event_lon,
    nmsz_lat, nmsz_lon
)

distance_km = distance_m / 1000

# Assumed surface-wave velocity bounds
fast_velocity = 4.5
slow_velocity = 3.0
reference_velocity = 3.5

fast_arrival = origin + pd.Timedelta(
    seconds=distance_km / fast_velocity
)

slow_arrival = origin + pd.Timedelta(
    seconds=distance_km / slow_velocity
)

reference_arrival = origin + pd.Timedelta(
    seconds=distance_km / reference_velocity
)

print("\nMaule origin:", origin)
print("Epicentral distance:", round(distance_km, 2), "km")
print("Fast estimated arrival:", fast_arrival)
print("Reference arrival:", reference_arrival)
print("Slow estimated arrival:", slow_arrival)

# These are travel-time estimates, not observed
# phase picks. The surface-wave train may last longer.

# =====================================================
# 4. SELECT SEVEN-DAY BEFORE/AFTER EVENTS
# =====================================================

threshold = 1.6
window_days = 7

duration = pd.Timedelta(days=window_days)

start = reference_arrival - duration
end = reference_arrival + duration

selected = df.loc[
    (df["mag"] >= threshold)
    & (df["time"] >= start)
    & (df["time"] < end)
].copy()

selected["Period"] = np.where(
    selected["time"] < reference_arrival,
    "Before",
    "After"
)

selected["Hours_After_Arrival"] = (
    selected["time"] - reference_arrival
).dt.total_seconds() / 3600

selected["Days_After_Arrival"] = (
    selected["Hours_After_Arrival"] / 24
)

before = selected[
    selected["Period"] == "Before"
].copy()

after = selected[
    selected["Period"] == "After"
].copy()

print("\n==========================================")
print("SEVEN-DAY EARTHQUAKE COUNTS")
print("==========================================")

print("Magnitude threshold:", threshold)
print("Before:", len(before))
print("After:", len(after))

# =====================================================
# 5. PRINT INDIVIDUAL POST-MAULE EVENTS
# =====================================================

columns_to_show = [
    "time",
    "mag",
    "latitude",
    "longitude",
    "depth",
    "Hours_After_Arrival",
    "Days_After_Arrival"
]

if "id" in after.columns:
    columns_to_show.insert(0, "id")

print("\n==========================================")
print("POST-MAULE EARTHQUAKES")
print("==========================================")

if after.empty:
    print("No events found.")
else:
    print(
        after[columns_to_show].to_string(
            index=False
        )
    )

after.to_csv(
    RESULTS / "11_maule_post_events.csv",
    index=False
)

selected.to_csv(
    RESULTS / "11_maule_before_after_events.csv",
    index=False
)

# =====================================================
# 6. FIGURE 26: POST-MAULE EVENT TIMING
# =====================================================

fig, ax = plt.subplots(figsize=(10, 5))

if not after.empty:

    ax.scatter(
        after["Days_After_Arrival"],
        after["mag"],
        s=90,
        edgecolors="black",
        zorder=3
    )

    for i, (_, row) in enumerate(
        after.iterrows(), start=1
    ):
        ax.annotate(
            str(i),
            (
                row["Days_After_Arrival"],
                row["mag"]
            ),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9
        )

ax.axvline(
    0,
    color="red",
    linestyle="--",
    label="Estimated surface-wave arrival"
)

ax.set_xlim(-0.2, 7.2)
ax.set_xlabel("Days after estimated Maule arrival")
ax.set_ylabel("Local earthquake magnitude")
ax.set_title(
    "Timing of NMSZ Earthquakes After 2010 Maule"
)

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "26_maule_event_timing.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 7. FIGURE 27: SPATIAL DISTRIBUTION
# =====================================================

fig, ax = plt.subplots(figsize=(8, 7))

# Show all regional M >= 1.6 earthquakes
# in the year 2010 as background context.
background = df.loc[
    (df["time"].dt.year == 2010)
    & (df["mag"] >= threshold)
]

ax.scatter(
    background["longitude"],
    background["latitude"],
    s=12,
    color="lightgray",
    label="Other 2010 earthquakes",
    zorder=1
)

if not before.empty:
    ax.scatter(
        before["longitude"],
        before["latitude"],
        marker="x",
        s=80,
        label="7 days before",
        zorder=3
    )

if not after.empty:

    ax.scatter(
        after["longitude"],
        after["latitude"],
        s=after["mag"] ** 3 * 18,
        marker="o",
        edgecolors="black",
        label="7 days after",
        zorder=4
    )

    for i, (_, row) in enumerate(
        after.iterrows(), start=1
    ):
        ax.annotate(
            str(i),
            (row["longitude"], row["latitude"]),
            xytext=(6, 5),
            textcoords="offset points"
        )

ax.set_xlim(-91.5, -88.0)
ax.set_ylim(35.0, 38.0)

ax.set_xlabel("Longitude (degrees)")
ax.set_ylabel("Latitude (degrees)")
ax.set_title(
    "NMSZ Earthquakes Around the 2010 Maule Event"
)

# Approximate east-west distance correction
ax.set_aspect(
    1 / np.cos(np.deg2rad(nmsz_lat)),
    adjustable="box"
)

ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "27_maule_spatial_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 8. PAIRWISE SPATIAL-TEMPORAL SEPARATION
# =====================================================

# Exploratory definition only:
# Two events are flagged as a close pair if
# separation <= 20 km and <= 24 hours.
#
# This is not a formal declustering algorithm.

pair_rows = []

if len(after) >= 2:

    events = after.reset_index(drop=True)

    for i in range(len(events)):
        for j in range(i + 1, len(events)):

            e1 = events.iloc[i]
            e2 = events.iloc[j]

            distance_m, _, _ = gps2dist_azimuth(
                e1["latitude"],
                e1["longitude"],
                e2["latitude"],
                e2["longitude"]
            )

            distance_km = distance_m / 1000

            dt_hours = abs(
                (e2["time"] - e1["time"])
                .total_seconds()
            ) / 3600

            close_pair = (
                distance_km <= 20
                and dt_hours <= 24
            )

            pair_rows.append({
                "Event_1": i + 1,
                "Event_2": j + 1,
                "Distance_km": distance_km,
                "Time_Separation_hours": dt_hours,
                "Close_Pair": close_pair
            })

pairs = pd.DataFrame(
    pair_rows,
    columns=[
        "Event_1",
        "Event_2",
        "Distance_km",
        "Time_Separation_hours",
        "Close_Pair"
    ]
)

pairs.to_csv(
    RESULTS / "11_maule_event_pairs.csv",
    index=False
)

print("\n==========================================")
print("SPATIAL-TEMPORAL CLUSTER CHECK")
print("==========================================")

if pairs.empty:
    print("Too few events for pairwise comparison.")
else:
    print(pairs.to_string(index=False))

    print(
        "\nClose pairs (<=20 km and <=24 h):",
        int(pairs["Close_Pair"].sum())
    )

# =====================================================
# 9. FIGURE 28: CUMULATIVE COUNTS
# =====================================================

# Include the whole 14-day window.
# Plot cumulative counts with arrival at day 0.

selected = selected.sort_values("time").copy()

relative_days = (
    selected["time"] - reference_arrival
).dt.total_seconds() / 86400

fig, ax = plt.subplots(figsize=(10, 5))

# Include the baseline at -7 days.
x_times = np.concatenate([
    [-7.0],
    relative_days.to_numpy()
])

y_counts = np.arange(len(x_times))

ax.step(
    x_times,
    y_counts,
    where="post",
    linewidth=1.8
)

ax.axvline(
    0,
    color="red",
    linestyle="--",
    label="Estimated Maule arrival"
)

ax.set_xlim(-7, 7)
ax.set_xlabel("Days relative to Maule arrival")
ax.set_ylabel("Cumulative local earthquakes")
ax.set_title(
    "Cumulative NMSZ Seismicity Around Maule"
)

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "28_maule_cumulative_seismicity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 10. SAVE SUMMARY
# =====================================================

summary = pd.DataFrame({
    "Metric": [
        "Maule origin UTC",
        "Estimated arrival UTC",
        "Magnitude threshold",
        "Window days",
        "Earthquakes before",
        "Earthquakes after",
        "First post-event delay (days)",
        "Number of close event pairs"
    ],
    "Value": [
        origin.isoformat(),
        reference_arrival.isoformat(),
        threshold,
        window_days,
        len(before),
        len(after),
        (
            after["Days_After_Arrival"].min()
            if not after.empty
            else np.nan
        ),
        (
            int(pairs["Close_Pair"].sum())
            if not pairs.empty
            else 0
        )
    ]
})

summary.to_csv(
    RESULTS / "11_maule_timing_summary.csv",
    index=False
)

# =====================================================
# 11. COMPLETION
# =====================================================

print("\n==========================================")
print("SCRIPT 11 COMPLETED")
print("==========================================")

print("\nFigures saved:")
print("26_maule_event_timing.png")
print("27_maule_spatial_distribution.png")
print("28_maule_cumulative_seismicity.png")

print("\nResults saved:")
print("11_maule_post_events.csv")
print("11_maule_before_after_events.csv")
print("11_maule_event_pairs.csv")
print("11_maule_timing_summary.csv")
