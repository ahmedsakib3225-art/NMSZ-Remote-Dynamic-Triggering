#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 01:42:05 2026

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
# 2. LOAD EARTHQUAKE CATALOG
# =====================================================

catalog_file = DATA / "NMSZ_Tohoku_2011_catalog.csv"

df = pd.read_csv(catalog_file)

# Remove missing magnitude values
magnitudes = df["mag"].dropna().to_numpy()

print("======================================")
print("MAGNITUDE COMPLETENESS ANALYSIS")
print("======================================")

print("Number of earthquakes:", len(magnitudes))
print("Minimum magnitude:", np.min(magnitudes))
print("Maximum magnitude:", np.max(magnitudes))

# =====================================================
# 3. MAGNITUDE-FREQUENCY DISTRIBUTION
# =====================================================

bin_width = 0.2

# Start and end at multiples of bin width
lower = np.floor(magnitudes.min() / bin_width) * bin_width
upper = np.ceil(magnitudes.max() / bin_width) * bin_width

edges = np.arange(lower, upper + 2 * bin_width, bin_width)
counts, edges = np.histogram(magnitudes, bins=edges)

centers = (edges[:-1] + edges[1:]) / 2

# Maximum curvature: bin with maximum number of events
mc_preliminary = centers[np.argmax(counts)]

print("\nPreliminary Mc (maximum curvature):",
      round(mc_preliminary, 2))

print("NOTE: This is exploratory, not a validated Mc.")

# =====================================================
# 4. FIGURE 1: NON-CUMULATIVE FMD
# =====================================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    centers,
    counts,
    width=bin_width * 0.9,
    edgecolor="black"
)

ax.axvline(
    mc_preliminary,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Preliminary Mc = {mc_preliminary:.2f}"
)

ax.set_xlabel("Magnitude")
ax.set_ylabel("Number of earthquakes")
ax.set_title("NMSZ Frequency-Magnitude Distribution")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "04_frequency_magnitude_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 5. FIGURE 2: CUMULATIVE GUTENBERG-RICHTER
# =====================================================

# Cumulative number of earthquakes M >= threshold
thresholds = np.arange(
    lower,
    upper + bin_width,
    bin_width
)

cumulative = np.array([
    np.sum(magnitudes >= m)
    for m in thresholds
])

# Avoid zero counts on logarithmic scale
valid = cumulative > 0

fig, ax = plt.subplots(figsize=(8, 5))

ax.semilogy(
    thresholds[valid],
    cumulative[valid],
    "o-",
    linewidth=1.5
)

ax.axvline(
    mc_preliminary,
    color="red",
    linestyle="--",
    label=f"Preliminary Mc = {mc_preliminary:.2f}"
)

ax.set_xlabel("Magnitude threshold")
ax.set_ylabel("Cumulative number N(M >= m)")
ax.set_title("NMSZ Gutenberg-Richter Distribution")
ax.grid(alpha=0.25, which="both")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "05_gutenberg_richter_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 6. SAVE RESULTS
# =====================================================

fmd_table = pd.DataFrame({
    "Magnitude_Center": centers,
    "Event_Count": counts
})

fmd_table.to_csv(
    RESULTS / "02_frequency_magnitude_counts.csv",
    index=False
)

summary = pd.DataFrame({
    "Metric": [
        "Number of earthquakes",
        "Minimum magnitude",
        "Maximum magnitude",
        "Magnitude bin width",
        "Preliminary maximum-curvature Mc"
    ],
    "Value": [
        len(magnitudes),
        np.min(magnitudes),
        np.max(magnitudes),
        bin_width,
        mc_preliminary
    ]
})

summary.to_csv(
    RESULTS / "02_completeness_summary.csv",
    index=False
)

print("\n======================================")
print("ANALYSIS COMPLETED")
print("======================================")

print("Preliminary Mc:", round(mc_preliminary, 2))
print("Use with caution: only", len(magnitudes),
      "earthquakes are available.")

print("\nFigures saved in:", FIGURES)
print("Results saved in:", RESULTS)
