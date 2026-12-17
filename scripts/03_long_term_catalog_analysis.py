#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 01:48:23 2026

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

FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# =====================================================
# 2. LOAD LONG-TERM CATALOG
# =====================================================

file = DATA / "NMSZ_2008_2013_USGS.csv"

df = pd.read_csv(file)
df["time"] = pd.to_datetime(df["time"], utc=True)
df = df.sort_values("time")

print("===================================")
print("LONG-TERM NMSZ CATALOG")
print("===================================")
print("Total earthquakes:", len(df))
print("Magnitude range:", df.mag.min(), "to", df.mag.max())
print("First event:", df.time.min())
print("Last event:", df.time.max())

# =====================================================
# 3. ANNUAL EARTHQUAKE COUNTS
# =====================================================

yearly = (
    df.groupby(df["time"].dt.year)
    .size()
    .reindex(range(2008, 2014), fill_value=0)
)

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(yearly.index, yearly.values, width=0.7)
ax.set_xlabel("Year")
ax.set_ylabel("Number of earthquakes")
ax.set_title("NMSZ Annual Seismicity (2008-2013)")
ax.set_xticks(yearly.index)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(
    FIGURES / "06_annual_seismicity.png",
    dpi=300, bbox_inches="tight"
)
plt.show()

# =====================================================
# 4. FREQUENCY-MAGNITUDE DISTRIBUTION
# =====================================================

magnitudes = df["mag"].dropna().to_numpy()

bin_width = 0.1
lower = np.floor(magnitudes.min() / bin_width) * bin_width
upper = np.ceil(magnitudes.max() / bin_width) * bin_width

edges = np.round(
    np.arange(lower, upper + 2 * bin_width, bin_width),
    3
)

counts, _ = np.histogram(magnitudes, bins=edges)
centers = (edges[:-1] + edges[1:]) / 2

# Exploratory maximum-curvature estimate
mc = centers[np.argmax(counts)]

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    centers, counts, width=bin_width * 0.9,
    edgecolor="black"
)

ax.axvline(
    mc, color="red", linestyle="--",
    label=f"Exploratory Mc = {mc:.2f}"
)

ax.set_xlabel("Magnitude")
ax.set_ylabel("Number of earthquakes")
ax.set_title("NMSZ Magnitude-Frequency Distribution (2008-2013)")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(
    FIGURES / "07_long_term_magnitude_distribution.png",
    dpi=300, bbox_inches="tight"
)
plt.show()

# =====================================================
# 5. CUMULATIVE GUTENBERG-RICHTER DISTRIBUTION
# =====================================================

# Count events at or above each magnitude threshold
thresholds = np.round(edges[:-1], 3)

cumulative = np.array([
    np.count_nonzero(magnitudes >= threshold)
    for threshold in thresholds
])

valid = cumulative > 0

fig, ax = plt.subplots(figsize=(9, 5))

ax.semilogy(
    thresholds[valid],
    cumulative[valid],
    "o-", markersize=4
)

ax.axvline(
    mc, color="red", linestyle="--",
    label=f"Exploratory Mc = {mc:.2f}"
)

ax.set_xlabel("Magnitude threshold")
ax.set_ylabel("Cumulative earthquakes, N(M >= m)")
ax.set_title("NMSZ Gutenberg-Richter Distribution (2008-2013)")
ax.grid(which="both", alpha=0.25)
ax.legend()

fig.tight_layout()
fig.savefig(
    FIGURES / "08_long_term_gutenberg_richter.png",
    dpi=300, bbox_inches="tight"
)
plt.show()

# =====================================================
# 6. SAVE RESULTS
# =====================================================

yearly.rename("Earthquake_Count").to_csv(
    RESULTS / "03_annual_counts.csv",
    header=True
)

fmd = pd.DataFrame({
    "Magnitude_Center": centers,
    "Event_Count": counts
})

fmd.to_csv(
    RESULTS / "03_long_term_fmd.csv",
    index=False
)

summary = pd.DataFrame({
    "Metric": [
        "Total earthquakes",
        "Minimum magnitude",
        "Maximum magnitude",
        "Exploratory Mc",
        "Magnitude bin width"
    ],
    "Value": [
        len(df),
        magnitudes.min(),
        magnitudes.max(),
        mc,
        bin_width
    ]
})

summary.to_csv(
    RESULTS / "03_long_term_summary.csv",
    index=False
)

print("\n===================================")
print("ANALYSIS COMPLETED")
print("===================================")
print("Exploratory Mc:", round(mc, 2))
print("Note: Mc requires further validation.")
print("Figures saved in:", FIGURES)
print("Results saved in:", RESULTS)
