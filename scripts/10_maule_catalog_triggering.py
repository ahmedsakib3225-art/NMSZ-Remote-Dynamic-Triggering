#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 03:22:52 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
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
# 2. LOAD LONG-TERM EARTHQUAKE CATALOG
# =====================================================

catalog_file = DATA / "NMSZ_2008_2013_USGS.csv"

df = pd.read_csv(catalog_file)

df["time"] = pd.to_datetime(
    df["time"], utc=True, errors="coerce"
)

df["mag"] = pd.to_numeric(
    df["mag"], errors="coerce"
)

df = df.dropna(subset=["time", "mag"])
df = df.sort_values("time").copy()

print("==========================================")
print("2010 MAULE DYNAMIC TRIGGERING ANALYSIS")
print("==========================================")

print("Catalog earthquakes:", len(df))

# =====================================================
# 3. MAULE EARTHQUAKE INFORMATION
# =====================================================

origin = pd.Timestamp(
    "2010-02-27 06:34:11", tz="UTC"
)

# USGS preferred epicenter
event_lat = -36.122
event_lon = -72.898

# Approximate center of NMSZ study region
nmsz_lat = 36.5
nmsz_lon = -89.75

distance_m, azimuth, back_azimuth = (
    gps2dist_azimuth(
        event_lat,
        event_lon,
        nmsz_lat,
        nmsz_lon
    )
)

distance_km = distance_m / 1000

# Illustrative surface-wave group velocities
velocities = [4.5, 3.5, 3.0]

print("\nMAULE EARTHQUAKE")
print("Origin:", origin)
print("Epicentral distance:", round(distance_km, 2), "km")

print("\nApproximate surface-wave arrivals:")

arrival_rows = []

for velocity in velocities:

    travel_seconds = distance_km / velocity

    estimated_time = origin + pd.Timedelta(
        seconds=travel_seconds
    )

    arrival_rows.append({
        "Group_Velocity_km_s": velocity,
        "Travel_Time_minutes": travel_seconds / 60,
        "Arrival_UTC": estimated_time.isoformat()
    })

    print(
        f"{velocity:.1f} km/s:",
        estimated_time
    )

# Provisional reference time:
# uses assumed 3.5 km/s, not a measured phase pick.
arrival = origin + pd.Timedelta(
    seconds=distance_km / 3.5
)

print("\nPROVISIONAL REFERENCE ARRIVAL:")
print(arrival)

pd.DataFrame(arrival_rows).to_csv(
    RESULTS / "10_maule_arrival_estimates.csv",
    index=False
)

# =====================================================
# 4. TEST SETTINGS
# =====================================================

windows = [1, 3, 7]
thresholds = [1.6, 1.7, 1.8]

n_random = 1000
rng = np.random.default_rng(42)

# =====================================================
# 5. GENERATE RANDOM CONTROL DATES
# =====================================================

catalog_start = pd.Timestamp(
    "2008-01-01", tz="UTC"
)

catalog_end = pd.Timestamp(
    "2014-01-01", tz="UTC"
)

# Keep all 7-day comparison windows within catalog
control_start = catalog_start + pd.Timedelta(days=7)
control_end = catalog_end - pd.Timedelta(days=7)

tohoku_origin = pd.Timestamp(
    "2011-03-11 05:46:24", tz="UTC"
)

# Exclude dates near both target teleseisms
excluded_events = [origin, tohoku_origin]

control_dates = []

while len(control_dates) < n_random:

    random_sec = rng.integers(
        int(control_start.timestamp()),
        int(control_end.timestamp())
    )

    random_date = pd.Timestamp(
        int(random_sec), unit="s", tz="UTC"
    )

    if all(
        abs((random_date - event).total_seconds())
        > 14 * 86400
        for event in excluded_events
    ):
        control_dates.append(random_date)

# =====================================================
# 6. EARTHQUAKE COUNTING FUNCTION
# =====================================================

def count_before_after(event_times, center, days):
    """
    Count earthquakes in equal-duration windows.

    Before: [center-days, center)
    After:  [center, center+days)
    """

    duration = pd.Timedelta(days=days)

    before = np.count_nonzero(
        (event_times >= center - duration)
        & (event_times < center)
    )

    after = np.count_nonzero(
        (event_times >= center)
        & (event_times < center + duration)
    )

    return int(before), int(after)

# =====================================================
# 7. PERFORM STATISTICAL TESTS
# =====================================================

results = []
random_records = []

for mag_threshold in thresholds:

    filtered = df.loc[
        df["mag"] >= mag_threshold
    ]

    event_times = pd.DatetimeIndex(
        filtered["time"]
    )

    print("\n--------------------------------------")
    print("Magnitude threshold:", mag_threshold)
    print("Earthquakes retained:", len(filtered))

    for days in windows:

        before, after = count_before_after(
            event_times, arrival, days
        )

        total = before + after
        change = after - before

        # --------------------------------------
        # One-sided exact binomial test
        # --------------------------------------

        if total > 0:

            p_binomial = binomtest(
                after,
                total,
                p=0.5,
                alternative="greater"
            ).pvalue

            beta = (
                after - total / 2
            ) / np.sqrt(total / 4)

        else:

            # No events: no evidence of increase.
            p_binomial = 1.0
            beta = np.nan

        # --------------------------------------
        # Random-date null distribution
        # --------------------------------------

        random_changes = []

        for random_date in control_dates:

            r_before, r_after = count_before_after(
                event_times, random_date, days
            )

            random_change = r_after - r_before

            random_changes.append(random_change)

            random_records.append({
                "Magnitude_Threshold": mag_threshold,
                "Window_Days": days,
                "Random_Date": random_date.isoformat(),
                "Count_Difference": random_change
            })

        random_changes = np.asarray(
            random_changes, dtype=int
        )

        p_random = (
            np.count_nonzero(random_changes >= change)
            + 1
        ) / (n_random + 1)

        results.append({
            "Magnitude_Threshold": mag_threshold,
            "Window_Days": days,
            "Before": before,
            "After": after,
            "Total": total,
            "Count_Difference": change,
            "Beta": beta,
            "Binomial_p": p_binomial,
            "Random_Date_p": p_random
        })

# =====================================================
# 8. SAVE NUMERICAL RESULTS
# =====================================================

results_df = pd.DataFrame(results)
random_df = pd.DataFrame(random_records)

results_df.to_csv(
    RESULTS / "10_maule_triggering_tests.csv",
    index=False
)

random_df.to_csv(
    RESULTS / "10_maule_random_date_distribution.csv",
    index=False
)

print("\n==========================================")
print("MAULE STATISTICAL RESULTS")
print("==========================================")

print(results_df.to_string(index=False))

# =====================================================
# 9. FIGURE 23: BEFORE / AFTER COMPARISON
# =====================================================

seven_day = results_df[
    results_df["Window_Days"] == 7
].copy()

x = np.arange(len(seven_day))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    x - width / 2,
    seven_day["Before"],
    width,
    label="Before Maule"
)

ax.bar(
    x + width / 2,
    seven_day["After"],
    width,
    label="After Maule"
)

ax.set_xticks(x)

ax.set_xticklabels([
    f"M >= {m:.1f}"
    for m in seven_day["Magnitude_Threshold"]
])

ax.set_xlabel("Magnitude threshold")
ax.set_ylabel("Number of local earthquakes")
ax.set_title(
    "NMSZ Seismicity: 7 Days Before and After Maule"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "23_maule_before_after_counts.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 10. FIGURE 24: RANDOM-DATE COMPARISON
# =====================================================

selected = random_df[
    (random_df["Magnitude_Threshold"] == 1.7)
    & (random_df["Window_Days"] == 7)
]

observed = results_df.loc[
    (results_df["Magnitude_Threshold"] == 1.7)
    & (results_df["Window_Days"] == 7),
    "Count_Difference"
].iloc[0]

changes = selected["Count_Difference"].to_numpy()

bins = np.arange(
    changes.min() - 0.5,
    changes.max() + 1.5,
    1
)

fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(
    changes,
    bins=bins,
    edgecolor="black"
)

ax.axvline(
    observed,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Maule count change = {observed}"
)

ax.set_xlabel("After minus before earthquake count")
ax.set_ylabel("Number of random dates")
ax.set_title(
    "Maule Random-Date Test: M >= 1.7, 7 Days"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "24_maule_random_date_test.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 11. FIGURE 25: BINOMIAL TEST RESULTS
# =====================================================

fig, ax = plt.subplots(figsize=(9, 5))

for mag_threshold in thresholds:

    subset = results_df[
        results_df["Magnitude_Threshold"]
        == mag_threshold
    ]

    ax.plot(
        subset["Window_Days"],
        subset["Binomial_p"],
        "o-",
        label=f"M >= {mag_threshold:.1f}"
    )

ax.axhline(
    0.05,
    color="red",
    linestyle="--",
    label="Nominal p = 0.05"
)

ax.set_xlabel("Comparison window (days)")
ax.set_ylabel("One-sided binomial p-value")
ax.set_title(
    "2010 Maule: Seismicity Rate-Change Tests"
)

ax.set_xticks(windows)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "25_maule_binomial_results.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 12. COMPLETION MESSAGE
# =====================================================

print("\n==========================================")
print("SCRIPT 10 COMPLETED")
print("==========================================")

print("\nFigures saved:")
print("23_maule_before_after_counts.png")
print("24_maule_random_date_test.png")
print("25_maule_binomial_results.png")

print("\nResults saved:")
print("10_maule_arrival_estimates.csv")
print("10_maule_triggering_tests.csv")
print("10_maule_random_date_distribution.csv")

print("\nIMPORTANT:")
print("Arrival time is approximate, not picked.")
print("Completeness thresholds remain exploratory.")
print("Results do not test earthquakes hidden")
print("during the passing surface-wave train.")
print("Multiple windows and thresholds are tested.")
