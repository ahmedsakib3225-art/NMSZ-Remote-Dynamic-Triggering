#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 01:51:54 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
# 2. LOAD THE SIX-YEAR CATALOG
# =====================================================

catalog_file = DATA / "NMSZ_2008_2013_USGS.csv"

df = pd.read_csv(catalog_file)
df["time"] = pd.to_datetime(df["time"], utc=True)
df["mag"] = pd.to_numeric(df["mag"], errors="coerce")

df = df.dropna(subset=["time", "mag"]).copy()
df["year"] = df["time"].dt.year

df = df[df["year"].between(2008, 2013)]

years = np.arange(2008, 2014)

print("========================================")
print("ANNUAL CATALOG COMPLETENESS ANALYSIS")
print("========================================")
print("Total earthquakes:", len(df))

# =====================================================
# 3. COMMON MAGNITUDE BINS
# =====================================================

bin_width = 0.1

# Centers: ..., 1.45, 1.55, 1.65, ...
# Edges:   ..., 1.40, 1.50, 1.60, ...
edges = np.arange(0.0, 4.11, bin_width)
centers = (edges[:-1] + edges[1:]) / 2

# Candidate threshold for comparison only
candidate_threshold = 1.6

annual_results = []
fmd_results = []

# =====================================================
# 4. CALCULATE ANNUAL MAXIMUM CURVATURE
# =====================================================

for year in years:

    mags = df.loc[df["year"] == year, "mag"].to_numpy()

    counts, _ = np.histogram(mags, bins=edges)

    if len(mags) > 0:
        peak_count = counts.max()
        peak_bins = centers[counts == peak_count]

        # Smallest peak magnitude if tied
        mc = peak_bins[0]
        n_above = np.count_nonzero(
            mags >= candidate_threshold
        )
    else:
        mc = np.nan
        n_above = 0

    annual_results.append({
        "Year": year,
        "Total_Events": len(mags),
        "Exploratory_Mc": mc,
        "Events_M_ge_1_6": n_above
    })

    for mag_center, count in zip(centers, counts):
        fmd_results.append({
            "Year": year,
            "Magnitude_Center": mag_center,
            "Event_Count": count
        })

annual = pd.DataFrame(annual_results)
annual_fmd = pd.DataFrame(fmd_results)

print("\nANNUAL RESULTS")
print(annual.to_string(index=False))

# =====================================================
# 5. FIGURE 09: ANNUAL EXPLORATORY Mc
# =====================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    annual["Year"],
    annual["Exploratory_Mc"],
    "o-",
    linewidth=2,
    markersize=7
)

ax.axhline(
    candidate_threshold,
    color="red",
    linestyle="--",
    label="Candidate threshold M = 1.6"
)

ax.set_xlabel("Year")
ax.set_ylabel("Exploratory Mc")
ax.set_title("NMSZ Annual Maximum-Curvature Estimates")
ax.set_xticks(years)
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()
fig.savefig(
    FIGURES / "09_annual_completeness.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# =====================================================
# 6. FIGURE 10: ANNUAL MAGNITUDE DISTRIBUTIONS
# =====================================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(13, 7),
    sharex=True,
    sharey=True
)

for ax, year in zip(axes.flat, years):

    counts = annual_fmd.loc[
        annual_fmd["Year"] == year,
        "Event_Count"
    ].to_numpy()

    mc = annual.loc[
        annual["Year"] == year,
        "Exploratory_Mc"
    ].iloc[0]

    ax.bar(
        centers,
        counts,
        width=0.09,
        edgecolor="black",
        linewidth=0.4
    )

    ax.axvline(
        mc,
        color="red",
        linestyle="--"
    )

    ax.set_title(f"{year} | Mc = {mc:.2f}")
    ax.set_xlim(0.5, 3.5)
    ax.grid(axis="y", alpha=0.2)

fig.supxlabel("Magnitude")
fig.supylabel("Number of earthquakes")
fig.suptitle(
    "Annual Frequency-Magnitude Distributions",
    fontsize=14
)

fig.tight_layout()
fig.savefig(
    FIGURES / "10_annual_magnitude_distributions.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# =====================================================
# 7. FIGURE 11: COUNTS ABOVE CANDIDATE THRESHOLD
# =====================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    annual["Year"],
    annual["Total_Events"],
    label="All reported magnitudes",
    alpha=0.45
)

ax.bar(
    annual["Year"],
    annual["Events_M_ge_1_6"],
    label="Magnitude >= 1.6"
)

ax.set_xlabel("Year")
ax.set_ylabel("Number of earthquakes")
ax.set_title("Annual Earthquake Counts by Magnitude Threshold")
ax.set_xticks(years)
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(
    FIGURES / "11_annual_threshold_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# =====================================================
# 8. SAVE NUMERICAL RESULTS
# =====================================================

annual.to_csv(
    RESULTS / "04_annual_completeness.csv",
    index=False
)

annual_fmd.to_csv(
    RESULTS / "04_annual_fmd.csv",
    index=False
)

# =====================================================
# 9. COMPLETION MESSAGE
# =====================================================

print("\n========================================")
print("SCRIPT 04 COMPLETED")
print("========================================")

print("\nFigures saved:")
print("09_annual_completeness.png")
print("10_annual_magnitude_distributions.png")
print("11_annual_threshold_comparison.png")

print("\nResults saved:")
print("04_annual_completeness.csv")
print("04_annual_fmd.csv")

print("\nImportant:")
print("These Mc values are exploratory.")
print("M >= 1.6 is a candidate threshold,")
print("not a validated completeness magnitude.")
