#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 10:28:42 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# SCRIPT 20: GEOGRAPHIC SENSITIVITY ANALYSIS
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

# -----------------------------------------------------
# 1. LOAD ORIGINAL CATALOG
# -----------------------------------------------------

catalog = pd.read_csv(
    DATA / "NMSZ_2008_2013_USGS.csv"
)

catalog["time"] = pd.to_datetime(
    catalog["time"], utc=True, errors="coerce"
)

for col in ["mag", "latitude", "longitude"]:
    catalog[col] = pd.to_numeric(
        catalog[col], errors="coerce"
    )

catalog = catalog.dropna(
    subset=["time", "mag", "latitude", "longitude"]
).copy()

# -----------------------------------------------------
# 2. DEFINE GEOGRAPHIC REGIONS
# -----------------------------------------------------

# Region A: original broad catalog.
#
# Region B: exploratory central rectangle,
# NOT an official boundary of the NMSZ.

LAT_MIN, LAT_MAX = 35.5, 37.0
LON_MIN, LON_MAX = -90.5, -89.0

core_mask = (
    catalog["latitude"].between(
        LAT_MIN, LAT_MAX
    )
    & catalog["longitude"].between(
        LON_MIN, LON_MAX
    )
)

regions = {
    "Broad catalog": catalog.copy(),
    "Exploratory core": catalog.loc[
        core_mask
    ].copy()
}

print("=" * 58)
print("SCRIPT 20: GEOGRAPHIC SENSITIVITY ANALYSIS")
print("=" * 58)

for region, events in regions.items():
    print(f"{region}: {len(events)} earthquakes")

# -----------------------------------------------------
# 3. EARTHQUAKE ARRIVAL TIMES
# -----------------------------------------------------

# Same provisional times used in Script 18.

EVENTS = {
    "Maule 2010": pd.Timestamp(
        "2010-02-27T07:13:21.508775Z"
    ),
    "Tohoku 2011": pd.Timestamp(
        "2011-03-11T06:34:46Z"
    ),
    "Indian Ocean 2012": pd.Timestamp(
        "2012-04-11T09:53:20.523785Z"
    )
}

THRESHOLDS = [1.6, 1.7, 1.8]
WINDOWS = [1, 3, 7]

# -----------------------------------------------------
# 4. GENERATE ONE COMMON SET OF RANDOM DATES
# -----------------------------------------------------

rng = np.random.default_rng(42)
N_RANDOM = 10000

start = pd.Timestamp(
    "2008-01-08T00:00:00Z"
)

end = pd.Timestamp(
    "2013-12-25T00:00:00Z"
)

excluded = list(EVENTS.values())
buffer = pd.Timedelta(days=14)

control_dates = []

while len(control_dates) < N_RANDOM:

    samples = rng.integers(
        int(start.timestamp()),
        int(end.timestamp()),
        size=15000
    )

    dates = pd.to_datetime(
        samples, unit="s", utc=True
    )

    for date in dates:

        if all(
            abs(date - target) > buffer
            for target in excluded
        ):
            control_dates.append(date)

        if len(control_dates) >= N_RANDOM:
            break

control_ns = np.array(
    [t.value for t in control_dates],
    dtype=np.int64
)

NS_DAY = 86400 * 10**9

# -----------------------------------------------------
# 5. EFFICIENT COUNTING FUNCTION
# -----------------------------------------------------

def count_before_after(times, centers, days):
    """
    Before: [center-days, center)
    After:  [center, center+days)
    """

    centers = np.atleast_1d(
        np.asarray(centers, dtype=np.int64)
    )

    duration = days * NS_DAY

    first = np.searchsorted(
        times, centers - duration
    )

    middle = np.searchsorted(
        times, centers
    )

    last = np.searchsorted(
        times, centers + duration
    )

    return middle - first, last - middle

# -----------------------------------------------------
# 6. REPEAT THE SAME ANALYSIS IN BOTH REGIONS
# -----------------------------------------------------

rows = []

for region_name, region_data in regions.items():

    print("\n" + "=" * 58)
    print("REGION:", region_name)
    print("=" * 58)

    for threshold in THRESHOLDS:

        filtered = region_data[
            region_data["mag"] >= threshold
        ]

        times = np.sort(
            filtered["time"]
            .astype("int64")
            .to_numpy()
        )

        for event_name, arrival in EVENTS.items():

            for days in WINDOWS:

                before, after = count_before_after(
                    times, [arrival.value], days
                )

                before = int(before[0])
                after = int(after[0])

                difference = after - before

                random_before, random_after = (
                    count_before_after(
                        times, control_ns, days
                    )
                )

                null_changes = (
                    random_after - random_before
                )

                random_p = (
                    np.count_nonzero(
                        null_changes >= difference
                    ) + 1
                ) / (N_RANDOM + 1)

                rows.append({
                    "Region": region_name,
                    "Catalog_Events": len(region_data),
                    "Event": event_name,
                    "Magnitude_Threshold": threshold,
                    "Window_Days": days,
                    "Before": before,
                    "After": after,
                    "Count_Difference": difference,
                    "Random_Date_p": random_p
                })

results_df = pd.DataFrame(rows)

results_df.to_csv(
    RESULTS / "20_geographic_sensitivity_tests.csv",
    index=False
)

# -----------------------------------------------------
# 7. PRINT SEVEN-DAY COMPARISON
# -----------------------------------------------------

seven_day = results_df[
    results_df["Window_Days"] == 7
].copy()

print("\n" + "=" * 58)
print("SEVEN-DAY RESULTS")
print("=" * 58)

print(seven_day.to_string(index=False))

# -----------------------------------------------------
# 8. COMPARE BROAD AND CORE COUNTS
# -----------------------------------------------------

comparison = seven_day.pivot_table(
    index=["Event", "Magnitude_Threshold"],
    columns="Region",
    values=["Before", "After", "Count_Difference",
            "Random_Date_p"],
    aggfunc="first"
)

comparison.columns = [
    f"{measurement}_{region}"
    for measurement, region in comparison.columns
]

comparison = comparison.reset_index()

comparison.to_csv(
    RESULTS / "20_broad_vs_core_comparison.csv",
    index=False
)

# -----------------------------------------------------
# 9. IDENTIFY TARGET-WINDOW EVENTS OUTSIDE CORE
# -----------------------------------------------------

outside = catalog.loc[~core_mask].copy()

outside_rows = []

for event_name, arrival in EVENTS.items():

    selected = outside[
        (outside["mag"] >= 1.6)
        & (outside["time"] >= arrival -
           pd.Timedelta(days=7))
        & (outside["time"] < arrival +
           pd.Timedelta(days=7))
    ].copy()

    selected["Target_Event"] = event_name

    selected["Days_From_Arrival"] = (
        selected["time"] - arrival
    ).dt.total_seconds() / 86400

    outside_rows.append(selected)

outside_review = pd.concat(
    outside_rows, ignore_index=True
)

outside_review.to_csv(
    RESULTS / "20_outside_core_target_events.csv",
    index=False
)

print("\n" + "=" * 58)
print("TARGET-WINDOW EVENTS OUTSIDE EXPLORATORY CORE")
print("=" * 58)

cols = [
    "Target_Event", "time", "mag",
    "latitude", "longitude", "Days_From_Arrival"
]

if "id" in outside_review:
    cols.insert(1, "id")

print(outside_review[cols].to_string(index=False))

# -----------------------------------------------------
# 10. FIGURE 52: GEOGRAPHIC REGIONS
# -----------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 8))

ax.scatter(
    catalog["longitude"],
    catalog["latitude"],
    s=12,
    alpha=0.25,
    label="Original catalog"
)

core = regions["Exploratory core"]

ax.scatter(
    core["longitude"],
    core["latitude"],
    s=10,
    alpha=0.65,
    label="Inside exploratory core"
)

from matplotlib.patches import Rectangle

rectangle = Rectangle(
    (LON_MIN, LAT_MIN),
    LON_MAX - LON_MIN,
    LAT_MAX - LAT_MIN,
    fill=False,
    edgecolor="red",
    linewidth=2,
    linestyle="--",
    label="Exploratory core boundary"
)

ax.add_patch(rectangle)

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title(
    "New Madrid Catalog: Geographic Sensitivity Regions"
)

ax.set_aspect("equal", adjustable="datalim")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "52_geographic_regions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# -----------------------------------------------------
# 11. FIGURE 53: SEVEN-DAY COUNT CHANGES
# -----------------------------------------------------

# Primary working threshold, M >= 1.7
selected = seven_day[
    seven_day["Magnitude_Threshold"] == 1.7
]

event_order = list(EVENTS.keys())

broad = (
    selected[selected["Region"] == "Broad catalog"]
    .set_index("Event")
    .reindex(event_order)
)

core_results = (
    selected[selected["Region"] == "Exploratory core"]
    .set_index("Event")
    .reindex(event_order)
)

x = np.arange(len(event_order))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    x - width / 2,
    broad["Count_Difference"],
    width,
    label="Broad catalog"
)

ax.bar(
    x + width / 2,
    core_results["Count_Difference"],
    width,
    label="Exploratory core"
)

ax.axhline(0, color="black", linewidth=1)

ax.set_xticks(x)
ax.set_xticklabels(event_order)

ax.set_ylabel("After minus before earthquake count")
ax.set_title(
    "Seven-Day Seismicity Changes: "
    "Geographic Sensitivity (M >= 1.7)"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "53_geographic_count_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# -----------------------------------------------------
# 12. FIGURE 54: NOMINAL RANDOM-DATE P-VALUES
# -----------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    event_order,
    broad["Random_Date_p"],
    "o-",
    label="Broad catalog"
)

ax.plot(
    event_order,
    core_results["Random_Date_p"],
    "s--",
    label="Exploratory core"
)

ax.axhline(
    0.05,
    color="red",
    linestyle=":",
    label="Nominal p = 0.05"
)

ax.set_ylabel("One-sided random-date p-value")
ax.set_ylim(0, 1.05)

ax.set_title(
    "Seven-Day Random-Date Tests: "
    "Geographic Sensitivity (M >= 1.7)"
)

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "54_geographic_pvalue_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# -----------------------------------------------------
# 13. FINAL SUMMARY
# -----------------------------------------------------

print("\n" + "=" * 58)
print("SCRIPT 20 COMPLETED")
print("=" * 58)

print("\nOriginal catalog preserved.")
print("Number of broad catalog events:", len(catalog))
print("Number of exploratory core events:", len(core))

print("\nFigures:")
print("52_geographic_regions.png")
print("53_geographic_count_comparison.png")
print("54_geographic_pvalue_comparison.png")

print("\nResults:")
print("20_geographic_sensitivity_tests.csv")
print("20_broad_vs_core_comparison.csv")
print("20_outside_core_target_events.csv")

print("\nScientific notes:")
print("- Core rectangle is exploratory.")
print("- Not an official NMSZ fault boundary.")
print("- All three events use identical regions.")
print("- Random control dates are shared.")
print("- P-values are nominal, not adjusted")
print("  for geographic region selection.")
print("- The broad catalog remains the baseline.")
