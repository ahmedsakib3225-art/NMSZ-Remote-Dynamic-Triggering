#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 01:55:33 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest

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
# 2. LOAD THE LONG-TERM CATALOG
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
print("TOHOKU DYNAMIC TRIGGERING TESTS")
print("==========================================")
print("Catalog earthquakes:", len(df))

# Approximate beginning of surface-wave arrival
arrival = pd.Timestamp(
    "2011-03-11 06:25:00",
    tz="UTC"
)

# Equal-duration before-and-after windows
windows = [1, 3, 7]

# Exploratory magnitude thresholds
thresholds = [1.6, 1.7, 1.8]

# Random-date test settings
n_random = 1000
rng = np.random.default_rng(42)

# =====================================================
# 3. CREATE RANDOM CONTROL DATES
# =====================================================

# Restrict control dates so all 7-day windows
# remain inside the downloaded catalog period.

control_start = pd.Timestamp(
    "2008-01-08 00:00:00", tz="UTC"
)

control_end = pd.Timestamp(
    "2013-12-24 00:00:00", tz="UTC"
)

# Exclude dates within 14 days of the Tohoku
# arrival, avoiding nearby Tohoku comparison dates.

random_dates = []

while len(random_dates) < n_random:

    start_sec = int(control_start.timestamp())
    end_sec = int(control_end.timestamp())

    random_sec = rng.integers(
        start_sec, end_sec
    )

    date = pd.Timestamp(
        int(random_sec),
        unit="s",
        tz="UTC"
    )

    if abs((date - arrival).total_seconds()) > 14 * 86400:
        random_dates.append(date)

# =====================================================
# 4. FUNCTION TO COUNT EARTHQUAKES
# =====================================================

def count_before_after(event_times, center, days):

    duration = pd.Timedelta(days=days)

    before = np.count_nonzero(
        (event_times >= center - duration) &
        (event_times < center)
    )

    after = np.count_nonzero(
        (event_times >= center) &
        (event_times < center + duration)
    )

    return int(before), int(after)


# =====================================================
# 5. BINOMIAL, BETA, RANDOM-DATE TESTS
# =====================================================

results = []
random_records = []

for mag_threshold in thresholds:

    # Only earthquakes meeting the threshold
    filtered = df[df["mag"] >= mag_threshold]

    event_times = filtered["time"].to_numpy(
        dtype="datetime64[ns]"
    )

    print("\n--------------------------------------")
    print("Magnitude threshold:", mag_threshold)
    print("Events retained:", len(filtered))

    for days in windows:

        center = arrival.to_datetime64()

        before, after = count_before_after(
            event_times, center, days
        )

        total = before + after

        # ---------------------------------
        # One-sided binomial test
        # H1: higher rate after arrival
        # ---------------------------------

        if total > 0:

            p_binomial = binomtest(
                after,
                total,
                p=0.5,
                alternative="greater"
            ).pvalue

            # p = 0.5 for equal time windows
            beta = (
                after - total * 0.5
            ) / np.sqrt(total * 0.25)

        else:
            p_binomial = 1.0
            beta = np.nan

        # ---------------------------------
        # Random-date null distribution
        # ---------------------------------

        random_changes = []

        for random_date in random_dates:

            r_before, r_after = count_before_after(
                event_times,
                random_date.to_datetime64(),
                days
            )

            change = r_after - r_before
            random_changes.append(change)

            random_records.append({
                "Magnitude_Threshold": mag_threshold,
                "Window_Days": days,
                "Random_Date": random_date.isoformat(),
                "Count_Difference": change
            })

        random_changes = np.array(random_changes)

        observed_change = after - before

        # Empirical one-sided probability,
        # with a finite-sample correction
        p_random = (
            np.count_nonzero(
                random_changes >= observed_change
            ) + 1
        ) / (n_random + 1)

        results.append({
            "Magnitude_Threshold": mag_threshold,
            "Window_Days": days,
            "Before": before,
            "After": after,
            "Total": total,
            "Count_Difference": observed_change,
            "Beta": beta,
            "Binomial_p": p_binomial,
            "Random_Date_p": p_random
        })

# =====================================================
# 6. SAVE NUMERICAL RESULTS
# =====================================================

results_df = pd.DataFrame(results)
random_df = pd.DataFrame(random_records)

results_df.to_csv(
    RESULTS / "05_tohoku_triggering_tests.csv",
    index=False
)

random_df.to_csv(
    RESULTS / "05_random_date_distribution.csv",
    index=False
)

print("\n==========================================")
print("STATISTICAL RESULTS")
print("==========================================")

print(results_df.to_string(index=False))

# =====================================================
# 7. FIGURE 12: BEFORE / AFTER COUNTS
# =====================================================

seven_day = results_df[
    results_df["Window_Days"] == 7
]

x = np.arange(len(seven_day))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    x - width / 2,
    seven_day["Before"],
    width,
    label="Before Tohoku"
)

ax.bar(
    x + width / 2,
    seven_day["After"],
    width,
    label="After Tohoku"
)

ax.set_xticks(x)
ax.set_xticklabels([
    f"M >= {m:.1f}"
    for m in seven_day["Magnitude_Threshold"]
])

ax.set_xlabel("Magnitude threshold")
ax.set_ylabel("Number of earthquakes")
ax.set_title(
    "NMSZ Earthquake Counts: 7 Days Before and After Tohoku"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "12_tohoku_before_after_counts.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 8. FIGURE 13: RANDOM-DATE COMPARISON
# =====================================================

# Focus on M >= 1.7 and the 7-day window

selected = random_df[
    (random_df["Magnitude_Threshold"] == 1.7) &
    (random_df["Window_Days"] == 7)
]

observed = results_df[
    (results_df["Magnitude_Threshold"] == 1.7) &
    (results_df["Window_Days"] == 7)
]["Count_Difference"].iloc[0]

fig, ax = plt.subplots(figsize=(9, 5))

changes = selected["Count_Difference"].to_numpy()

bins = np.arange(
    changes.min() - 0.5,
    changes.max() + 1.5,
    1
)

ax.hist(
    changes,
    bins=bins,
    edgecolor="black",
    alpha=0.8
)

ax.axvline(
    observed,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Observed Tohoku change = {observed}"
)

ax.set_xlabel(
    "After minus before earthquake count"
)
ax.set_ylabel("Number of random dates")

ax.set_title(
    "Random-Date Null Test: M >= 1.7, 7-Day Window"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "13_random_date_test.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 9. FIGURE 14: BINOMIAL TEST RESULTS
# =====================================================

fig, ax = plt.subplots(figsize=(9, 5))

for mag_threshold in thresholds:

    subset = results_df[
        results_df["Magnitude_Threshold"] == mag_threshold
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
ax.set_title("Tohoku Seismicity Rate-Change Tests")

ax.set_xticks(windows)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "14_binomial_test_results.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 10. COMPLETION MESSAGE
# =====================================================

print("\n==========================================")
print("SCRIPT 05 COMPLETED")
print("==========================================")

print("\nFigures saved:")
print("12_tohoku_before_after_counts.png")
print("13_random_date_test.png")
print("14_binomial_test_results.png")

print("\nResults saved:")
print("05_tohoku_triggering_tests.csv")
print("05_random_date_distribution.csv")

print("\nIMPORTANT:")
print("Results are exploratory.")
print("Magnitude completeness is not fully validated.")
print("A large p-value is not proof of no triggering.")
print("Multiple windows and thresholds were tested.")
