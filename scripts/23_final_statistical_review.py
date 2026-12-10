#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 10:37:47 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest

# ====================================================
# SCRIPT 23: FINAL STATISTICAL ROBUSTNESS REVIEW
# ====================================================

PROJECT = Path(
    "/Users/asakib/Documents/First Semester/"
    "Global Seismology/Project"
)

DATA = PROJECT / "data"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

# Main exploratory comparison:
# Magnitude >= 1.7; 7 days on either side.
MAG_MIN = 1.7
WINDOW_DAYS = 7

N_RANDOM = 10000
RNG = np.random.default_rng(2026)

# Optional regional sensitivity
LAT_MIN, LAT_MAX = 35.5, 37.0
LON_MIN, LON_MAX = -90.5, -89.0

# Simplified space-time cluster criterion
CLUSTER_KM = 20.0
CLUSTER_HOURS = 24.0

EVENTS = {
    "Maule 2010":
        pd.Timestamp("2010-02-27T07:13:21.508775Z"),
    "Tohoku 2011":
        pd.Timestamp("2011-03-11T06:34:46Z"),
    "Indian Ocean 2012":
        pd.Timestamp("2012-04-11T09:53:20.523785Z")
}

# ====================================================
# 1. LOAD CATALOG
# ====================================================

df = pd.read_csv(
    DATA / "NMSZ_2008_2013_USGS.csv"
)

df["time"] = pd.to_datetime(
    df["time"], utc=True, errors="coerce"
)

for column in ["mag", "latitude", "longitude"]:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

df = df.dropna(
    subset=["time", "mag", "latitude", "longitude"]
)

if "type" in df.columns:
    df = df[
        df["type"].str.lower() == "earthquake"
    ]

df = (
    df[df["mag"] >= MAG_MIN]
    .sort_values("time")
    .reset_index(drop=True)
)

core_mask = (
    df["latitude"].between(LAT_MIN, LAT_MAX)
    & df["longitude"].between(LON_MIN, LON_MAX)
)

regions = {
    "Broad": df.copy(),
    "Exploratory_Core": df.loc[core_mask].copy()
}

print("=" * 55)
print("SCRIPT 23: FINAL STATISTICAL REVIEW")
print("=" * 55)

print("Primary magnitude threshold:", MAG_MIN)
print("Window duration:", WINDOW_DAYS, "days")
print("Broad-catalog events:", len(df))

# ====================================================
# 2. HAVERSINE DISTANCE
# ====================================================

def distance_km(lat1, lon1, lat2, lon2):

    radius = 6371.0

    p1 = np.radians(lat1)
    p2 = np.radians(lat2)

    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)

    a = (
        np.sin(dp / 2)**2
        + np.cos(p1) * np.cos(p2)
        * np.sin(dl / 2)**2
    )

    return 2 * radius * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )

# ====================================================
# 3. SIMPLE CLUSTER-COLLAPSED CATALOG
# ====================================================

def collapse_clusters(catalog):
    """
    Exploratory connected-component clustering.

    Events are linked if separated by no more
    than 24 h and 20 km. Connected events form
    one group.

    The first event represents each group.

    This is NOT formal Gardner-Knopoff,
    Reasenberg or ETAS declustering.
    """

    data = (
        catalog.sort_values("time")
        .reset_index(drop=True)
        .copy()
    )

    n = len(data)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a

    max_dt = pd.Timedelta(
        hours=CLUSTER_HOURS
    )

    for i in range(n):
        j = i + 1

        while (
            j < n
            and data.loc[j, "time"]
            - data.loc[i, "time"] <= max_dt
        ):
            dist = distance_km(
                data.loc[i, "latitude"],
                data.loc[i, "longitude"],
                data.loc[j, "latitude"],
                data.loc[j, "longitude"]
            )

            if dist <= CLUSTER_KM:
                union(i, j)

            j += 1

    data["Cluster_ID"] = [
        find(i) for i in range(n)
    ]

    cluster_sizes = (
        data.groupby("Cluster_ID").size()
    )

    data["Cluster_Size"] = data[
        "Cluster_ID"
    ].map(cluster_sizes)

    # Earliest event in each cluster.
    representatives = (
        data.drop_duplicates(
            "Cluster_ID", keep="first"
        )
        .sort_values("time")
        .copy()
    )

    return representatives, data

# ====================================================
# 4. BEFORE/AFTER COUNT FUNCTION
# ====================================================

def count_events(times_ns, centers_ns, days):

    centers = np.atleast_1d(
        np.asarray(
            centers_ns, dtype=np.int64
        )
    )

    duration = days * 86400 * 10**9

    left = np.searchsorted(
        times_ns, centers - duration
    )

    middle = np.searchsorted(
        times_ns, centers
    )

    right = np.searchsorted(
        times_ns, centers + duration
    )

    return middle - left, right - middle

# ====================================================
# 5. LOCAL CONTROL-DATE SAMPLING
# ====================================================

def matched_controls(target):
    """
    Select random control dates within
    +/-90 days of the target and the same
    calendar year.

    Exclude +/-14 days around each of
    the three studied teleseisms.

    This provides a locally matched
    empirical comparison.
    """

    year_start = pd.Timestamp(
        f"{target.year}-01-01",
        tz="UTC"
    )

    year_end = pd.Timestamp(
        f"{target.year + 1}-01-01",
        tz="UTC"
    )

    low = max(
        target - pd.Timedelta(days=90),
        year_start + pd.Timedelta(days=7)
    )

    high = min(
        target + pd.Timedelta(days=90),
        year_end - pd.Timedelta(days=7)
    )

    if low >= high:
        raise ValueError(
            "Insufficient matched-control interval"
        )

    low_ns = low.value
    high_ns = high.value

    accepted = []

    while len(accepted) < N_RANDOM:

        draws = RNG.integers(
            low_ns, high_ns,
            size=N_RANDOM
        )

        mask = np.ones(
            len(draws), dtype=bool
        )

        for event_time in EVENTS.values():

            exclusion = (
                14 * 86400 * 10**9
            )

            mask &= (
                np.abs(draws - event_time.value)
                > exclusion
            )

        accepted.extend(
            draws[mask].tolist()
        )

    return np.array(
        accepted[:N_RANDOM],
        dtype=np.int64
    )

# Use the same matched controls for all regions
# and both original and cluster-collapsed data.
control_sets = {
    event: matched_controls(time)
    for event, time in EVENTS.items()
}

# ====================================================
# 6. RUN FOUR COMPARISONS
# ====================================================

result_rows = []
cluster_rows = []

for region_name, catalog in regions.items():

    collapsed, labeled = collapse_clusters(
        catalog
    )

    labeled["Region"] = region_name

    cluster_rows.append(labeled)

    versions = {
        "Original_Events": catalog,
        "Cluster_Representatives": collapsed
    }

    print("\nREGION:", region_name)
    print("Original events:", len(catalog))
    print("Cluster representatives:", len(collapsed))

    for version_name, source in versions.items():

        times = np.sort(
            source["time"]
            .astype("int64")
            .to_numpy()
        )

        for event_name, target in EVENTS.items():

            before, after = count_events(
                times,
                [target.value],
                WINDOW_DAYS
            )

            before = int(before[0])
            after = int(after[0])

            difference = after - before
            total = before + after

            # Simple conditional binomial p-value.
            # Assumes equal independent event rates.
            if total:
                binomial_p = binomtest(
                    after, total,
                    p=0.5,
                    alternative="greater"
                ).pvalue
            else:
                binomial_p = 1.0

            controls = control_sets[event_name]

            rand_before, rand_after = (
                count_events(
                    times, controls,
                    WINDOW_DAYS
                )
            )

            null_changes = (
                rand_after - rand_before
            )

            empirical_p = (
                np.count_nonzero(
                    null_changes >= difference
                ) + 1
            ) / (N_RANDOM + 1)

            result_rows.append({
                "Region": region_name,
                "Catalog_Version": version_name,
                "Event": event_name,
                "Before": before,
                "After": after,
                "Count_Difference": difference,
                "Binomial_p": binomial_p,
                "Matched_Random_Date_p": empirical_p,
                "Mean_Control_Difference":
                    float(np.mean(null_changes)),
                "Control_95th_Percentile":
                    float(np.percentile(
                        null_changes, 95
                    ))
            })

results_df = pd.DataFrame(result_rows)

results_df.to_csv(
    RESULTS / "23_final_statistical_comparison.csv",
    index=False
)

cluster_df = pd.concat(
    cluster_rows, ignore_index=True
)

cluster_df.to_csv(
    RESULTS / "23_cluster_assignments.csv",
    index=False
)

# ====================================================
# 7. HOLM ADJUSTMENT FOR THREE PRIMARY EVENT TESTS
# ====================================================

# Applied only to the three broad-catalog
# original-event comparisons.
#
# This is an exploratory correction, not a
# preregistered confirmatory test.

primary_mask = (
    (results_df["Region"] == "Broad")
    & (
        results_df["Catalog_Version"]
        == "Original_Events"
    )
)

primary = results_df.loc[
    primary_mask
].copy().reset_index(drop=True)

pvalues = primary[
    "Matched_Random_Date_p"
].to_numpy()

order = np.argsort(pvalues)
adjusted = np.empty(len(pvalues))

running_max = 0.0

for rank, idx in enumerate(order):

    candidate = (
        (len(pvalues) - rank) * pvalues[idx]
    )

    running_max = max(
        running_max, candidate
    )

    adjusted[idx] = min(
        running_max, 1.0
    )

primary["Holm_Adjusted_p"] = adjusted

primary.to_csv(
    RESULTS / "23_primary_three_event_tests.csv",
    index=False
)

# ====================================================
# 8. PLOT FIGURE 60
# ====================================================

fig, ax = plt.subplots(figsize=(10, 5))

events = list(EVENTS.keys())
x = np.arange(len(events))
width = 0.20

styles = [
    ("Broad", "Original_Events",
     "Broad: original"),
    ("Broad", "Cluster_Representatives",
     "Broad: cluster-collapsed"),
    ("Exploratory_Core", "Original_Events",
     "Core: original"),
    ("Exploratory_Core", "Cluster_Representatives",
     "Core: cluster-collapsed")
]

for i, (region, version, label) in enumerate(styles):

    subset = results_df[
        (results_df["Region"] == region)
        & (results_df["Catalog_Version"] == version)
    ].set_index("Event").reindex(events)

    ax.bar(
        x + (i - 1.5) * width,
        subset["Count_Difference"],
        width,
        label=label
    )

ax.axhline(0, color="black", linewidth=1)

ax.set_xticks(x)
ax.set_xticklabels(events)
ax.set_ylabel("Seven-day count difference")
ax.set_title(
    "Sensitivity to Geography and "
    "Space-Time Clustering (M >= 1.7)"
)

ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(
    FIGURES / "60_final_clustering_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# ====================================================
# 9. PLOT FIGURE 61
# ====================================================

fig, ax = plt.subplots(figsize=(10, 5))

for region, version, label in styles:

    subset = results_df[
        (results_df["Region"] == region)
        & (results_df["Catalog_Version"] == version)
    ].set_index("Event").reindex(events)

    ax.plot(
        events,
        subset["Matched_Random_Date_p"],
        "o-",
        label=label
    )

ax.axhline(
    0.05,
    linestyle="--",
    color="red",
    label="Nominal p = 0.05"
)

ax.set_ylim(0, 1.05)
ax.set_ylabel("Matched random-date p-value")
ax.set_title(
    "Statistical Sensitivity to "
    "Geography and Clustering"
)

ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(
    FIGURES / "61_final_statistical_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# ====================================================
# 10. FINAL CONSOLE REPORT
# ====================================================

print("\n" + "=" * 60)
print("PRIMARY THREE-EVENT COMPARISON")
print("=" * 60)

print(primary.to_string(index=False))

print("\n" + "=" * 60)
print("ALL GEOGRAPHIC AND CLUSTER TESTS")
print("=" * 60)

print(results_df.to_string(index=False))

print("\n" + "=" * 60)
print("SCRIPT 23 COMPLETED")
print("=" * 60)

print("\nFigures:")
print("60_final_clustering_sensitivity.png")
print("61_final_statistical_sensitivity.png")

print("\nResults:")
print("23_final_statistical_comparison.csv")
print("23_primary_three_event_tests.csv")
print("23_cluster_assignments.csv")

print("\nScientific notes:")
print("- M >= 1.7 remains a provisional threshold.")
print("- Control dates are matched within +/-90 days.")
print("- Clustering uses an exploratory 20 km, 24 h rule.")
print("- Collapsing clusters is not formal declustering.")
print("- Holm adjustment covers the three primary")
print("  event comparisons only.")
print("- Prior threshold and window searches mean")
print("  this is still an exploratory analysis.")
print("- Statistical association is not causation.")
