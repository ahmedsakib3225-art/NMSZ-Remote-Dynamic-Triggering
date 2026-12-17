#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 04:00:26 2026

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
# 2. ANALYSIS SETTINGS
# =====================================================

THRESHOLDS = [1.6, 1.7, 1.8]
WINDOWS = [1, 3, 7]

# Monte Carlo iterations
N_RANDOM = 10000

# Bootstrap repetitions for exploratory Mc
N_BOOTSTRAP = 500

RNG = np.random.default_rng(42)

# Bin width for magnitude-frequency distribution
MAG_BIN_WIDTH = 0.1
MAG_BINS = np.arange(0.0, 4.51, MAG_BIN_WIDTH)

# Three provisional surface-wave arrival times
# obtained in our earlier scripts.
EVENTS = {
    "Maule 2010": pd.Timestamp(
        "2010-02-27 07:13:21.508775",
        tz="UTC"
    ),
    "Tohoku 2011": pd.Timestamp(
        "2011-03-11 06:34:46",
        tz="UTC"
    ),
    "Indian Ocean 2012": pd.Timestamp(
        "2012-04-11 09:53:20.523785",
        tz="UTC"
    )
}

# The second event's exact location-specific
# arrival time is not essential for day-scale
# counts, but all arrival times remain estimates.

# =====================================================
# 3. LOAD SIX-YEAR CATALOG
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

df["year"] = df["time"].dt.year

print("=" * 55)
print("SCRIPT 18: FINAL CATALOG VALIDATION")
print("=" * 55)

print("Total earthquakes:", len(df))
print("First event:", df["time"].min())
print("Last event:", df["time"].max())

# =====================================================
# 4. EXPLORATORY MAXIMUM-CURVATURE Mc
# =====================================================

def estimate_mc(magnitudes):
    """
    Maximum-curvature estimate based on the
    modal bin in a frequency-magnitude histogram.

    This is NOT a validated detection threshold.
    """

    magnitudes = np.asarray(
        magnitudes, dtype=float
    )

    magnitudes = magnitudes[
        np.isfinite(magnitudes)
    ]

    if len(magnitudes) == 0:
        return np.nan

    counts, edges = np.histogram(
        magnitudes,
        bins=MAG_BINS
    )

    peak_index = np.argmax(counts)

    return float(
        (edges[peak_index] + edges[peak_index + 1])
        / 2
    )


overall_mc = estimate_mc(df["mag"])

print("\n======================================")
print("OVERALL MAGNITUDE COMPLETENESS")
print("======================================")

print("Exploratory maximum-curvature Mc:",
      round(overall_mc, 2))

# =====================================================
# 5. ANNUAL Mc AND BOOTSTRAP STABILITY
# =====================================================

annual_rows = []

for year in range(2008, 2014):

    subset = df[df["year"] == year]

    magnitudes = subset["mag"].to_numpy()

    mc = estimate_mc(magnitudes)

    bootstrap_mcs = []

    for _ in range(N_BOOTSTRAP):

        sample = RNG.choice(
            magnitudes,
            size=len(magnitudes),
            replace=True
        )

        bootstrap_mcs.append(
            estimate_mc(sample)
        )

    lower = np.percentile(
        bootstrap_mcs, 2.5
    )

    upper = np.percentile(
        bootstrap_mcs, 97.5
    )

    annual_rows.append({
        "Year": year,
        "Total_Events": len(subset),
        "Exploratory_Mc": mc,
        "Bootstrap_Lower": lower,
        "Bootstrap_Upper": upper,
        "Events_M_ge_1_6":
            int(np.sum(magnitudes >= 1.6)),
        "Events_M_ge_1_7":
            int(np.sum(magnitudes >= 1.7)),
        "Events_M_ge_1_8":
            int(np.sum(magnitudes >= 1.8))
    })

annual_df = pd.DataFrame(annual_rows)

annual_df.to_csv(
    RESULTS / "18_annual_completeness_validation.csv",
    index=False
)

print("\n======================================")
print("ANNUAL COMPLETENESS DIAGNOSTICS")
print("======================================")

print(annual_df.to_string(index=False))

# Bootstrap intervals reflect sampling variability
# of the histogram mode. They do not incorporate
# changing network detection capability.

# =====================================================
# 6. PREPARE CATALOG TIMES FOR FAST COUNTING
# =====================================================

# Convert dates to integer nanoseconds since epoch.
# This allows efficient searchsorted counting.

NS_PER_DAY = 86400 * 10**9

catalog_times = {}

for threshold in THRESHOLDS:

    subset = df.loc[
        df["mag"] >= threshold, "time"
    ]

    catalog_times[threshold] = np.sort(
        subset.astype("int64").to_numpy()
    )


def count_windows(times, centers_ns, days):
    """
    Return before and after counts for one or
    multiple UTC reference times.

    Before: [center - days, center)
    After:  [center, center + days)
    """

    centers_ns = np.atleast_1d(
        np.asarray(centers_ns, dtype=np.int64)
    )

    duration_ns = days * NS_PER_DAY

    left = np.searchsorted(
        times,
        centers_ns - duration_ns,
        side="left"
    )

    middle = np.searchsorted(
        times,
        centers_ns,
        side="left"
    )

    right = np.searchsorted(
        times,
        centers_ns + duration_ns,
        side="left"
    )

    before = middle - left
    after = right - middle

    return before, after


# =====================================================
# 7. GENERATE COMMON CONTROL-DATE POPULATION
# =====================================================

# Restrict controls so all 7-day comparison
# windows remain within the catalog time range.

catalog_start = pd.Timestamp(
    "2008-01-01", tz="UTC"
)

catalog_end = pd.Timestamp(
    "2014-01-01", tz="UTC"
)

control_start = catalog_start + pd.Timedelta(
    days=7
)

control_end = catalog_end - pd.Timedelta(
    days=7
)

# Exclude control centers within 14 days of
# any of the three target earthquakes.
# This is the same rule for every target event.

exclusion_ns = 14 * NS_PER_DAY

event_centers_ns = np.array(
    [time.value for time in EVENTS.values()],
    dtype=np.int64
)


def draw_control_dates(n):
    """
    Draw random dates from the same reference
    population, excluding target-event intervals.
    """

    accepted = []

    minimum = int(
        control_start.timestamp()
    )

    maximum = int(
        control_end.timestamp()
    )

    while len(accepted) < n:

        candidate_seconds = RNG.integers(
            minimum,
            maximum,
            size=max(n - len(accepted), 100)
        )

        candidate_ns = (
            candidate_seconds.astype(np.int64)
            * 10**9
        )

        keep = np.ones(
            len(candidate_ns), dtype=bool
        )

        for target in event_centers_ns:

            keep &= (
                np.abs(candidate_ns - target)
                > exclusion_ns
            )

        accepted.extend(
            candidate_ns[keep].tolist()
        )

    return np.asarray(
        accepted[:n],
        dtype=np.int64
    )


# One common eligible background population.
#
# Draw three sets from it so each Monte Carlo
# trial represents three hypothetical events.
# Sampling is with replacement.

controls = {
    event: draw_control_dates(N_RANDOM)
    for event in EVENTS
}

print("\n======================================")
print("RANDOM-DATE BACKGROUND")
print("======================================")

print("Control trials:", N_RANDOM)
print("Control window:", control_start, "to", control_end)
print("Excluded: +/-14 days around target events")

# =====================================================
# 8. COMPUTE OBSERVED AND RANDOM-DATE STATISTICS
# =====================================================

observed_rows = []

# Each column represents one of 27 tests:
# 3 events x 3 thresholds x 3 windows.
null_columns = []

for event_name, arrival in EVENTS.items():

    center_ns = arrival.value

    random_centers = controls[event_name]

    for threshold in THRESHOLDS:

        times = catalog_times[threshold]

        for days in WINDOWS:

            before, after = count_windows(
                times,
                [center_ns],
                days
            )

            before = int(before[0])
            after = int(after[0])

            total = before + after
            difference = after - before

            # One-sided exact binomial test
            if total > 0:

                p_binomial = binomtest(
                    after,
                    total,
                    p=0.5,
                    alternative="greater"
                ).pvalue

            else:
                p_binomial = 1.0

            # Random dates
            random_before, random_after = (
                count_windows(
                    times,
                    random_centers,
                    days
                )
            )

            random_differences = (
                random_after - random_before
            )

            empirical_p = (
                np.count_nonzero(
                    random_differences >= difference
                ) + 1
            ) / (N_RANDOM + 1)

            observed_rows.append({
                "Event": event_name,
                "Magnitude_Threshold": threshold,
                "Window_Days": days,
                "Before": before,
                "After": after,
                "Total": total,
                "Count_Difference": difference,
                "Binomial_p": p_binomial,
                "Random_Date_p": empirical_p
            })

            null_columns.append(
                random_differences
            )

observed_df = pd.DataFrame(observed_rows)

# Shape: 10000 Monte Carlo trials x 27 tests
null_matrix = np.column_stack(
    null_columns
)

# =====================================================
# 9. MULTIPLE-TEST COMPARISON
# =====================================================

# Each row contains results for three simulated
# control events and all thresholds/windows.
#
# Maximum count increase in each trial:
null_max = np.max(
    null_matrix, axis=1
)

# A common maximum-statistic correction.
# It is conservative for tests with shorter
# windows or higher magnitude thresholds.
#
# This is a Monte Carlo family-wise benchmark,
# NOT a solution for nonstationary catalogs
# or dependent local earthquake sequences.

familywise_p = []

for difference in observed_df["Count_Difference"]:

    p = (
        np.count_nonzero(
            null_max >= difference
        ) + 1
    ) / (N_RANDOM + 1)

    familywise_p.append(p)

observed_df["Random_p_Familywise"] = familywise_p

# Additional simple Bonferroni adjustment
# for exact binomial p-values across 27 tests.
observed_df["Binomial_p_Bonferroni"] = np.minimum(
    observed_df["Binomial_p"] * 27,
    1.0
)

observed_df.to_csv(
    RESULTS / "18_validated_three_event_tests.csv",
    index=False
)

print("\n======================================")
print("FINAL THREE-EVENT STATISTICAL RESULTS")
print("======================================")

print(observed_df.to_string(index=False))

# Save the global null distribution for audit
pd.DataFrame({
    "Max_Count_Increase": null_max
}).to_csv(
    RESULTS / "18_global_null_distribution.csv",
    index=False
)

# =====================================================
# 10. SEVEN-DAY COMPARISON TABLE
# =====================================================

seven_day = observed_df[
    observed_df["Window_Days"] == 7
].copy()

seven_day.to_csv(
    RESULTS / "18_seven_day_final_comparison.csv",
    index=False
)

print("\n======================================")
print("SEVEN-DAY COMPARISON")
print("======================================")

print(seven_day.to_string(index=False))

# =====================================================
# 11. FIGURE 47: ANNUAL Mc DIAGNOSTICS
# =====================================================

fig, ax = plt.subplots(figsize=(9, 5))

y = annual_df["Exploratory_Mc"]

lower_error = (
    y - annual_df["Bootstrap_Lower"]
)

upper_error = (
    annual_df["Bootstrap_Upper"] - y
)

# Bootstrap percentile intervals need not
# contain the original histogram-mode estimate.
# Clip errors solely for plotting when necessary.
lower_error = np.maximum(lower_error, 0)
upper_error = np.maximum(upper_error, 0)

ax.errorbar(
    annual_df["Year"],
    y,
    yerr=[lower_error, upper_error],
    fmt="o-",
    capsize=5,
    label="Annual maximum-curvature estimate"
)

ax.axhline(
    1.6,
    linestyle="--",
    color="red",
    label="Candidate M = 1.6"
)

ax.axhline(
    1.8,
    linestyle=":",
    color="black",
    label="Sensitivity threshold M = 1.8"
)

ax.set_xlabel("Year")
ax.set_ylabel("Exploratory Mc")
ax.set_title(
    "NMSZ Annual Magnitude-Completeness Diagnostics"
)

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "47_final_completeness_validation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 12. FIGURE 48: SEVEN-DAY COUNT CHANGES
# =====================================================

event_order = list(EVENTS.keys())

x = np.arange(len(THRESHOLDS))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 5))

for i, event in enumerate(event_order):

    subset = (
        seven_day[seven_day["Event"] == event]
        .set_index("Magnitude_Threshold")
        .reindex(THRESHOLDS)
    )

    ax.bar(
        x + (i - 1) * width,
        subset["Count_Difference"],
        width,
        label=event
    )

ax.axhline(
    0,
    linewidth=1,
    color="black"
)

ax.set_xticks(x)
ax.set_xticklabels([
    f"M >= {m:.1f}" for m in THRESHOLDS
])

ax.set_xlabel("Magnitude threshold")
ax.set_ylabel(
    "After minus before earthquake count"
)

ax.set_title(
    "Three Distant Earthquakes: "
    "Seven-Day Local Seismicity Changes"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "48_final_seismicity_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 13. FIGURE 49: STATISTICAL COMPARISON
# =====================================================

# Compare event-specific empirical p-values
# with family-wise reference p-values.
#
# Plot the seven-day tests only, to keep the
# figure readable.

fig, ax = plt.subplots(figsize=(10, 5))

for event in event_order:

    subset = (
        seven_day[seven_day["Event"] == event]
        .sort_values("Magnitude_Threshold")
    )

    ax.plot(
        subset["Magnitude_Threshold"],
        subset["Random_Date_p"],
        "o-",
        label=f"{event}: nominal"
    )

    ax.plot(
        subset["Magnitude_Threshold"],
        subset["Random_p_Familywise"],
        "x--",
        label=f"{event}: family-wise"
    )

ax.axhline(
    0.05,
    color="red",
    linestyle=":",
    label="Nominal p = 0.05"
)

ax.set_xlabel("Magnitude threshold")
ax.set_ylabel("Empirical p-value")
ax.set_ylim(0, 1.05)

ax.set_title(
    "Seven-Day Random-Date Tests: "
    "Nominal vs Family-Wise"
)

ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "49_final_statistical_validation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 14. SAVE COMPACT FINAL SUMMARY
# =====================================================

summary_rows = []

for event in event_order:

    selected = observed_df[
        observed_df["Event"] == event
    ]

    selected_7 = selected[
        (selected["Magnitude_Threshold"] == 1.6)
        & (selected["Window_Days"] == 7)
    ].iloc[0]

    summary_rows.append({
        "Event": event,
        "Before_7_Days_M16":
            int(selected_7["Before"]),
        "After_7_Days_M16":
            int(selected_7["After"]),
        "Count_Change_M16":
            int(selected_7["Count_Difference"]),
        "Random_Date_p_M16":
            selected_7["Random_Date_p"],
        "Familywise_p_M16":
            selected_7["Random_p_Familywise"],
        "Minimum_Binomial_p":
            selected["Binomial_p"].min(),
        "Minimum_Random_Date_p":
            selected["Random_Date_p"].min()
    })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    RESULTS / "18_final_research_summary.csv",
    index=False
)

print("\n======================================")
print("FINAL RESEARCH SUMMARY")
print("======================================")

print(summary_df.to_string(index=False))

# =====================================================
# 15. COMPLETION
# =====================================================

print("\n======================================")
print("SCRIPT 18 COMPLETED")
print("======================================")

print("\nFigures saved:")
print("47_final_completeness_validation.png")
print("48_final_seismicity_comparison.png")
print("49_final_statistical_validation.png")

print("\nResults saved:")
print("18_annual_completeness_validation.csv")
print("18_validated_three_event_tests.csv")
print("18_global_null_distribution.csv")
print("18_seven_day_final_comparison.csv")
print("18_final_research_summary.csv")

print("\nIMPORTANT LIMITATIONS:")
print("- Maximum-curvature Mc is exploratory.")
print("- Bootstrap does not validate detection.")
print("- Control dates assume a reasonably")
print("  comparable long-term background.")
print("- Monte Carlo correction does not fully")
print("  account for local earthquake clustering.")
print("- No matched-filter search for microevents")
print("  during teleseismic shaking was performed.")
print("- No causal triggering claim is justified")
print("  from counts alone.")
