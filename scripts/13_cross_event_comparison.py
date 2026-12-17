#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 03:36:44 2026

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

RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# =====================================================
# 2. LOAD PREVIOUS RESULTS
# =====================================================

tohoku_pgv = pd.read_csv(
    RESULTS / "07_tohoku_station_comparison.csv"
)

maule_pgv = pd.read_csv(
    RESULTS / "12_maule_pgv_dynamic_stress.csv"
)

tohoku_tests = pd.read_csv(
    RESULTS / "05_tohoku_triggering_tests.csv"
)

maule_tests = pd.read_csv(
    RESULTS / "10_maule_triggering_tests.csv"
)

# =====================================================
# 3. SELECT COMMON QUALITY-CHECKED STATIONS
# =====================================================

# MPH is excluded due to unresolved response metadata.
# FVM is excluded because Maule waveforms were missing.

common_stations = ["PVMO", "PBMO", "UTMT", "SIUC"]

tohoku_pgv = tohoku_pgv[
    tohoku_pgv["Station"].isin(common_stations)
].copy()

maule_pgv = maule_pgv[
    maule_pgv["Station"].isin(common_stations)
].copy()

# Confirm all four stations are present in both files
for event_name, data in [
    ("Tohoku", tohoku_pgv),
    ("Maule", maule_pgv)
]:
    found = set(data["Station"])
    missing = set(common_stations) - found

    if missing:
        raise ValueError(
            f"{event_name} missing stations: {missing}"
        )

    if data["Station"].duplicated().any():
        raise ValueError(
            f"{event_name} contains duplicate stations."
        )

# Arrange both tables in the same station order
tohoku_pgv = (
    tohoku_pgv.set_index("Station")
    .loc[common_stations]
    .reset_index()
)

maule_pgv = (
    maule_pgv.set_index("Station")
    .loc[common_stations]
    .reset_index()
)

# =====================================================
# 4. STANDARDIZE THE STATION MEASUREMENTS
# =====================================================

# Tohoku: expanded window, Script 07
tohoku_station = pd.DataFrame({
    "Station": tohoku_pgv["Station"],
    "Event": "Tohoku 2011",
    "Transverse_PGV_mm_s":
        tohoku_pgv["Transverse_PGV_Expanded_mm_s"],
    "Vertical_PGV_mm_s":
        tohoku_pgv["Vertical_PGV_Expanded_mm_s"],
    "Stress_Proxy_kPa":
        tohoku_pgv["Stress_Proxy_kPa"]
})

# Maule: Script 12
maule_station = pd.DataFrame({
    "Station": maule_pgv["Station"],
    "Event": "Maule 2010",
    "Transverse_PGV_mm_s":
        maule_pgv["Transverse_PGV_mm_s"],
    "Vertical_PGV_mm_s":
        maule_pgv["Vertical_PGV_mm_s"],
    "Stress_Proxy_kPa":
        maule_pgv["Stress_Proxy_kPa"]
})

station_results = pd.concat(
    [maule_station, tohoku_station],
    ignore_index=True
)

station_results.to_csv(
    RESULTS / "13_cross_event_station_results.csv",
    index=False
)

# =====================================================
# 5. CALCULATE EVENT MEDIANS
# =====================================================

event_order = ["Maule 2010", "Tohoku 2011"]

event_summary = (
    station_results
    .groupby("Event")[
        [
            "Transverse_PGV_mm_s",
            "Vertical_PGV_mm_s",
            "Stress_Proxy_kPa"
        ]
    ]
    .median()
    .reindex(event_order)
    .reset_index()
)

event_summary = event_summary.rename(columns={
    "Transverse_PGV_mm_s":
        "Median_Transverse_PGV_mm_s",
    "Vertical_PGV_mm_s":
        "Median_Vertical_PGV_mm_s",
    "Stress_Proxy_kPa":
        "Median_Stress_Proxy_kPa"
})

event_summary["Stations_Used"] = 4
event_summary["Frequency_Band_Hz"] = "0.02-0.10"

# Note: wave windows differ between the two events.
event_summary["Waveform_Window_UTC"] = [
    "2010-02-27 06:55 to 08:15",
    "2011-03-11 06:20 to 07:15"
]

event_summary.to_csv(
    RESULTS / "13_cross_event_summary.csv",
    index=False
)

print("======================================")
print("CROSS-EVENT WAVE AMPLITUDE COMPARISON")
print("======================================")
print(event_summary.to_string(index=False))

# Ratio of event median PGV
maule_value = event_summary.loc[
    event_summary["Event"] == "Maule 2010",
    "Median_Transverse_PGV_mm_s"
].iloc[0]

tohoku_value = event_summary.loc[
    event_summary["Event"] == "Tohoku 2011",
    "Median_Transverse_PGV_mm_s"
].iloc[0]

pgv_ratio = tohoku_value / maule_value

print("\nTohoku / Maule transverse PGV ratio:",
      round(pgv_ratio, 3))

# =====================================================
# 6. COMBINE STATISTICAL TRIGGERING RESULTS
# =====================================================

tohoku_tests["Event"] = "Tohoku 2011"
maule_tests["Event"] = "Maule 2010"

combined_tests = pd.concat(
    [maule_tests, tohoku_tests],
    ignore_index=True
)

combined_tests = combined_tests[
    [
        "Event",
        "Magnitude_Threshold",
        "Window_Days",
        "Before",
        "After",
        "Count_Difference",
        "Beta",
        "Binomial_p",
        "Random_Date_p"
    ]
]

combined_tests.to_csv(
    RESULTS / "13_cross_event_triggering_tests.csv",
    index=False
)

print("\n======================================")
print("CROSS-EVENT TRIGGERING TESTS")
print("======================================")
print(combined_tests.to_string(index=False))

# =====================================================
# 7. FIGURE 31: STATION PGV COMPARISON
# =====================================================

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(common_stations))
width = 0.35

ax.bar(
    x - width / 2,
    maule_pgv["Transverse_PGV_mm_s"],
    width,
    label="Maule 2010"
)

ax.bar(
    x + width / 2,
    tohoku_pgv["Transverse_PGV_Expanded_mm_s"],
    width,
    label="Tohoku 2011"
)

ax.set_xticks(x)
ax.set_xticklabels(common_stations)

ax.set_xlabel("Seismic station")
ax.set_ylabel("Transverse PGV (mm/s)")
ax.set_title(
    "Maule vs Tohoku: Transverse PGV by Station"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "31_cross_event_station_pgv.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 8. FIGURE 32: MEDIAN DYNAMIC STRESS COMPARISON
# =====================================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    event_summary["Event"],
    event_summary["Median_Stress_Proxy_kPa"]
)

ax.set_ylabel("Median dynamic-stress proxy (kPa)")
ax.set_title(
    "Maule vs Tohoku: Estimated Dynamic Stress"
)

ax.grid(axis="y", alpha=0.25)

for i, value in enumerate(
    event_summary["Median_Stress_Proxy_kPa"]
):
    ax.text(
        i,
        value + 0.1,
        f"{value:.2f} kPa",
        ha="center",
        fontsize=11
    )

ax.set_ylim(
    0,
    event_summary["Median_Stress_Proxy_kPa"].max() * 1.2
)

fig.tight_layout()

fig.savefig(
    FIGURES / "32_cross_event_dynamic_stress.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 9. FIGURE 33: SEVEN-DAY SEISMICITY CHANGES
# =====================================================

seven_day = combined_tests[
    combined_tests["Window_Days"] == 7
].copy()

thresholds = [1.6, 1.7, 1.8]
x = np.arange(len(thresholds))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))

for event, offset in [
    ("Maule 2010", -width / 2),
    ("Tohoku 2011", width / 2)
]:
    subset = (
        seven_day[seven_day["Event"] == event]
        .set_index("Magnitude_Threshold")
        .reindex(thresholds)
    )

    changes = subset["Count_Difference"].to_numpy()

    ax.bar(
        x + offset,
        changes,
        width,
        label=event
    )

ax.axhline(0, color="black", linewidth=0.8)

ax.set_xticks(x)
ax.set_xticklabels([
    f"M >= {m:.1f}" for m in thresholds
])

ax.set_xlabel("Magnitude threshold")
ax.set_ylabel(
    "Earthquake count change (after - before)"
)
ax.set_title(
    "Maule vs Tohoku: Seven-Day Seismicity Changes"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "33_cross_event_seismicity_changes.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 10. SAVE SELECTED 7-DAY COMPARISON
# =====================================================

seven_day.to_csv(
    RESULTS / "13_seven_day_comparison.csv",
    index=False
)


print("- Dynamic stresses are approximate proxies.")
