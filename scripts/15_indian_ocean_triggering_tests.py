#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 03:42:31 2026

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
# 2. LOAD LONG-TERM NMSZ CATALOG
# =====================================================

catalog_file = DATA / "NMSZ_2008_2013_USGS.csv"

df = pd.read_csv(catalog_file)

df["time"] = pd.to_datetime(
    df["time"], utc=True, errors="coerce"
)

df["mag"] = pd.to_numeric(
    df["mag"], errors="coerce"
)

df = (
    df.dropna(subset=["time", "mag"])
    .sort_values("time")
    .copy()
)

print("==========================================")
print("2012 INDIAN OCEAN TRIGGERING ANALYSIS")
print("==========================================")
print("Total catalog events:", len(df))

# =====================================================
# 3. EVENT INFORMATION
# =====================================================

origin = pd.Timestamp(
    "2012-04-11 08:38:36",
    tz="UTC"
)

# Estimated arrival obtained in Script 14
arrival = pd.Timestamp(
    "2012-04-11 09:53:20.523785",
    tz="UTC"
)

# Other major earthquake in the same sequence
aftershock_origin = pd.Timestamp(
    "2012-04-11 10:43:09",
    tz="UTC"
)

print("\nMw 8.6 origin:", origin)
print("Provisional surface-wave arrival:", arrival)
print("Mw 8.2 origin:", aftershock_origin)

# =====================================================
# 4. ANALYSIS SETTINGS
# =====================================================

windows = [1, 3, 7]
thresholds = [1.6, 1.7, 1.8]

n_random = 1000
rng = np.random.default_rng(42)

# For an additional timing check, examine all
# earthquakes within the seven-day period.
max_window = pd.Timedelta(days=7)

# =====================================================
# 5. GENERATE CONTROL DATES
# =====================================================

catalog_start = pd.Timestamp(
    "2008-01-01", tz="UTC"
)

catalog_end = pd.Timestamp(
    "2014-01-01", tz="UTC"
)

# All 7-day windows must fit within the catalog.
control_start = catalog_start + max_window
control_end = catalog_end - max_window

# Exclude random centers near all three distant
# earthquake episodes.
tohoku = pd.Timestamp(
    "2011-03-11 05:46:24", tz="UTC"
)

maule = pd.Timestamp(
    "2010-02-27 06:34:11", tz="UTC"
)

excluded_events = [
    maule,
    tohoku,
    origin
]

exclusion_days = 14

random_dates = []

while len(random_dates) < n_random:

    random_seconds = rng.integers(
        int(control_start.timestamp()),
        int(control_end.timestamp())
    )

    random_date = pd.Timestamp(
        int(random_seconds),
        unit="s",
        tz="UTC"
    )

    # Avoid comparisons overlapping target periods.
    if all(
        abs(
            (random_date - event).total_seconds()
        ) > exclusion_days * 86400
        for event in excluded_events
    ):
        random_dates.append(random_date)

print("\nRandom control dates:", len(random_dates))

# =====================================================
# 6. FUNCTION: COUNT BEFORE AND AFTER
# =====================================================

def count_before_after(times, center, days):

    duration = pd.Timedelta(days=days)

    before = np.count_nonzero(
        (times >= center - duration)
        & (times < center)
    )

    after = np.count_nonzero(
        (times >= center)
        & (times < center + duration)
    )

    return int(before), int(after)


# =====================================================
# 7. BINOMIAL AND RANDOM-DATE TESTS
# =====================================================

results = []
random_records = []

for threshold in thresholds:

    filtered = df[df["mag"] >= threshold].copy()

    times = pd.DatetimeIndex(filtered["time"])

    print("\n------------------------------------------")
    print("Magnitude threshold:", threshold)
    print("Catalog events retained:", len(filtered))

    for days in windows:

        before, after = count_before_after(
            times, arrival, days
        )

        total = before + after
        difference = after - before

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

            p_binomial = 1.0
            beta = np.nan

        # --------------------------------------
        # Random-date empirical distribution
        # --------------------------------------

        random_changes = []

        for control in random_dates:

            cb, ca = count_before_after(
                times, control, days
            )

            change = ca - cb

            random_changes.append(change)

            random_records.append({
                "Magnitude_Threshold": threshold,
                "Window_Days": days,
                "Random_Date": control.isoformat(),
                "Count_Difference": change
            })

        random_changes = np.asarray(
            random_changes, dtype=int
        )

        p_random = (
            np.count_nonzero(
                random_changes >= difference
            ) + 1
        ) / (len(random_changes) + 1)

        results.append({
            "Magnitude_Threshold": threshold,
            "Window_Days": days,
            "Before": before,
            "After": after,
            "Total": total,
            "Count_Difference": difference,
            "Beta": beta,
            "Binomial_p": p_binomial,
            "Random_Date_p": p_random
        })

# =====================================================
# 8. SAVE STATISTICAL RESULTS
# =====================================================

results_df = pd.DataFrame(results)
random_df = pd.DataFrame(random_records)

# Bonferroni correction across all nine
# threshold/window combinations.
n_tests = len(results_df)

results_df["Binomial_p_Bonferroni"] = np.minimum(
    1.0,
    results_df["Binomial_p"] * n_tests
)

results_df["Random_p_Bonferroni"] = np.minimum(
    1.0,
    results_df["Random_Date_p"] * n_tests
)

results_df.to_csv(
    RESULTS / "15_indian_ocean_triggering_tests.csv",
    index=False
)

random_df.to_csv(
    RESULTS / "15_indian_ocean_random_dates.csv",
    index=False
)

print("\n==========================================")
print("STATISTICAL RESULTS")
print("==========================================")

print(results_df.to_string(index=False))

# =====================================================
# 9. EXTRACT LOCAL EARTHQUAKE TIMING
# =====================================================

# Use the lowest candidate magnitude threshold.
timing_threshold = 1.6

nearby_events = df[
    (df["mag"] >= timing_threshold)
    & (df["time"] >= arrival - max_window)
    & (df["time"] < arrival + max_window)
].copy()

nearby_events["Days_From_Arrival"] = (
    nearby_events["time"] - arrival
).dt.total_seconds() / 86400

nearby_events["Period"] = np.where(
    nearby_events["Days_From_Arrival"] < 0,
    "Before",
    "After"
)

nearby_events.to_csv(
    RESULTS / "15_indian_ocean_local_events.csv",
    index=False
)

print("\n==========================================")
print("LOCAL EARTHQUAKES WITHIN +/- 7 DAYS")
print("==========================================")

if nearby_events.empty:
    print("No events above the selected threshold.")
else:

    columns = [
        "time",
        "mag",
        "latitude",
        "longitude",
        "depth",
        "Days_From_Arrival",
        "Period"
    ]

    if "id" in nearby_events.columns:
        columns.insert(0, "id")

    print(
        nearby_events[columns].to_string(
            index=False
        )
    )

# =====================================================
# 10. FIGURE 36: BEFORE/AFTER COUNTS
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
    label="Before Indian Ocean event"
)

ax.bar(
    x + width / 2,
    seven_day["After"],
    width,
    label="After Indian Ocean event"
)

ax.set_xticks(x)

ax.set_xticklabels([
    f"M >= {m:.1f}"
    for m in seven_day["Magnitude_Threshold"]
])

ax.set_xlabel("Magnitude threshold")
ax.set_ylabel("Local earthquakes")
ax.set_title(
    "2012 Indian Ocean: Seven-Day Seismicity Counts"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "36_indian_ocean_before_after.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 11. FIGURE 37: RANDOM-DATE COMPARISON
# =====================================================

selected_random = random_df[
    (random_df["Magnitude_Threshold"] == 1.7)
    & (random_df["Window_Days"] == 7)
]

observed = results_df.loc[
    (results_df["Magnitude_Threshold"] == 1.7)
    & (results_df["Window_Days"] == 7),
    "Count_Difference"
].iloc[0]

changes = selected_random[
    "Count_Difference"
].to_numpy()

bins = np.arange(
    min(changes.min(), observed) - 0.5,
    max(changes.max(), observed) + 1.5,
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
    label=f"Observed difference = {observed}"
)

ax.set_xlabel(
    "After minus before earthquake count"
)

ax.set_ylabel("Number of random dates")

ax.set_title(
    "2012 Indian Ocean Random-Date Test "
    "(M >= 1.7, 7 Days)"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "37_indian_ocean_random_date.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 12. FIGURE 38: BINOMIAL P-VALUES
# =====================================================

fig, ax = plt.subplots(figsize=(9, 5))

for threshold in thresholds:

    subset = results_df[
        results_df["Magnitude_Threshold"] == threshold
    ]

    ax.plot(
        subset["Window_Days"],
        subset["Binomial_p"],
        "o-",
        label=f"M >= {threshold:.1f}"
    )

ax.axhline(
    0.05,
    color="red",
    linestyle="--",
    label="Nominal p = 0.05"
)

ax.set_xticks(windows)
ax.set_ylim(0, 1.05)

ax.set_xlabel("Comparison window (days)")
ax.set_ylabel("One-sided binomial p-value")
ax.set_title(
    "2012 Indian Ocean: Rate-Change Tests"
)

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "38_indian_ocean_binomial_tests.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 13. FIGURE 39: TIMING OF LOCAL EARTHQUAKES
# =====================================================

fig, ax = plt.subplots(figsize=(10, 5))

if not nearby_events.empty:

    ax.scatter(
        nearby_events["Days_From_Arrival"],
        nearby_events["mag"],
        s=85,
        edgecolors="black",
        zorder=3
    )

ax.axvline(
    0,
    color="red",
    linestyle="--",
    label="Estimated mainshock surface-wave arrival"
)

ax.set_xlim(-7, 7)
ax.set_xlabel(
    "Days relative to estimated wave arrival"
)
ax.set_ylabel("Local earthquake magnitude")

ax.set_title(
    "NMSZ Earthquake Timing Around "
    "the 2012 Indian Ocean Event"
)

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "39_indian_ocean_event_timing.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 14. FINAL MESSAGE
# =====================================================

print("\n==========================================")
print("SCRIPT 15 COMPLETED")
print("==========================================")

print("\nFigures saved:")
print("36_indian_ocean_before_after.png")
print("37_indian_ocean_random_date.png")
print("38_indian_ocean_binomial_tests.png")
print("39_indian_ocean_event_timing.png")

print("\nResults saved:")
print("15_indian_ocean_triggering_tests.csv")
print("15_indian_ocean_random_dates.csv")
print("15_indian_ocean_local_events.csv")

print("\nScientific cautions:")
print("- Arrival is estimated, not picked.")
print("- The 2012 Mw 8.2 event followed the mainshock.")
print("- Catalog completeness remains provisional.")
print("- Multiple comparisons require caution.")
print("- Local earthquake clustering can affect")
print("  simple before/after count statistics.")
