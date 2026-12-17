#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 03:53:02 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from obspy import UTCDateTime, read, read_inventory
from obspy.geodetics import gps2dist_azimuth
from obspy.signal.rotate import rotate_ne_rt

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

STATIONS = ["PVMO", "PBMO", "UTMT", "SIUC"]

# =====================================================
# 2. THREE EARTHQUAKES
# =====================================================

EVENTS = {
    "Maule 2010": {
        "origin": UTCDateTime("2010-02-27T06:34:11"),
        "latitude": -36.122,
        "longitude": -72.898,
        "folder": "maule_waveforms",
        "locations": {
            "PVMO": "",
            "PBMO": "",
            "UTMT": "01",
            "SIUC": ""
        },
        "cutoff": None
    },

    "Tohoku 2011": {
        "origin": UTCDateTime("2011-03-11T05:46:24"),
        "latitude": 38.297,
        "longitude": 142.373,
        "folder": "tohoku_waveforms",
        "locations": {
            "PVMO": "",
            "PBMO": "",
            "UTMT": "01",
            "SIUC": ""
        },
        "cutoff": None
    },

    "Indian Ocean 2012": {
        "origin": UTCDateTime("2012-04-11T08:38:36"),
        "latitude": 2.327,
        "longitude": 93.063,
        "folder": "sumatra_2012_waveforms",
        "locations": {
            "PVMO": "",
            "PBMO": "",
            "UTMT": "01",
            "SIUC": "00"
        },

        # Cut before the Mw 8.2 earthquake at
        # 10:43:09 UTC, with additional margin.
        "cutoff": UTCDateTime(
            "2012-04-11T10:40:00"
        )
    }
}

EVENT_ORDER = list(EVENTS.keys())

# =====================================================
# 3. STANDARD PROCESSING SETTINGS
# =====================================================

FREQ_MIN = 0.02
FREQ_MAX = 0.10

SHEAR_MODULUS = 30e9
WAVE_SPEED = 3500.0

# Both windows start 15 minutes before the
# predicted 3.5 km/s surface-wave arrival.
#
# 55-minute: -15 to +40 minutes
# 45-minute: -15 to +30 minutes

WINDOWS = {
    55: (-15, 40),
    45: (-15, 30)
}

measurements = []
failures = []

print("=" * 55)
print("THREE-EVENT ROBUSTNESS ANALYSIS")
print("=" * 55)

# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def align_component(trace, start, end, fs):
    """
    Align trace samples to one common time grid
    without extrapolating beyond available data.
    """

    npts = int(round((end - start) * fs)) + 1

    target = np.arange(npts) / fs

    original = (
        float(trace.stats.starttime - start)
        + np.arange(trace.stats.npts)
        / trace.stats.sampling_rate
    )

    if (
        target[0] < original[0] - 1e-6
        or target[-1] > original[-1] + 1e-6
    ):
        raise ValueError(
            "Insufficient waveform coverage"
        )

    return np.interp(target, original, trace.data)


def angle_error(a, b):
    return abs((a - b + 180) % 360 - 180)


def peak(data):
    return float(np.max(np.abs(data)))


def get_historical_channel(
    inventory, station, location, code, time
):
    """
    Select exactly one historical channel.
    """

    selected = inventory.select(
        network="NM",
        station=station,
        location=location,
        channel=code,
        time=time
    )

    found = []

    for network in selected:
        for sta in network:
            for channel in sta.channels:

                if (
                    channel.code == code
                    and channel.location_code == location
                ):
                    found.append(channel)

    if len(found) != 1:
        raise ValueError(
            f"{code}: expected one channel, "
            f"found {len(found)}"
        )

    return found[0]


def check_response(channel):
    """
    Compare calculated sensitivity with reported
    sensitivity at the reference frequency.
    """

    response = channel.response
    sensitivity = response.instrument_sensitivity

    if sensitivity is None:
        raise ValueError("Missing sensitivity")

    f = sensitivity.frequency
    reported = sensitivity.value

    if not f or not reported or reported <= 0:
        raise ValueError("Invalid sensitivity")

    if sensitivity.input_units.upper() != "M/S":
        raise ValueError(
            "Unexpected response input units"
        )

    evaluated = abs(
        response.get_evalresp_response_for_frequencies(
            [f], output="VEL"
        )[0]
    )

    ratio = evaluated / reported

    if (
        not np.isfinite(ratio)
        or not (0.8 <= ratio <= 1.2)
    ):
        raise ValueError(
            f"Response sensitivity mismatch: {ratio:.4g}"
        )

    return ratio


# =====================================================
# 5. PROCESS ALL THREE EVENTS
# =====================================================

for event_name, info in EVENTS.items():

    print("\n" + "=" * 55)
    print("EVENT:", event_name)
    print("=" * 55)

    folder = DATA / info["folder"]
    origin = info["origin"]

    for station in STATIONS:

        location = info["locations"][station]

        tag = (
            f"{station}_{location}"
            if location else station
        )

        raw_file = folder / f"{tag}_raw.mseed"
        xml_file = folder / f"{tag}_response.xml"

        print("\nStation:", station)

        try:

            if not raw_file.exists():
                raise FileNotFoundError(str(raw_file))

            if not xml_file.exists():
                raise FileNotFoundError(str(xml_file))

            st = read(str(raw_file))
            inv = read_inventory(str(xml_file))

            # -------------------------------------
            # Select three waveform components
            # -------------------------------------

            components = {}
            metadata = {}

            for code in ["BHZ", "BHN", "BHE"]:

                matching = st.select(
                    network="NM",
                    station=station,
                    location=location,
                    channel=code
                )

                if len(matching) != 1:
                    raise ValueError(
                        f"{code}: {len(matching)} traces"
                    )

                components[code] = matching[0]

                metadata[code] = get_historical_channel(
                    inv, station, location, code, origin
                )

            if st.get_gaps():
                raise ValueError(
                    "Gaps or overlaps in waveform stream"
                )

            fs = components["BHZ"].stats.sampling_rate

            if any(
                not np.isclose(
                    tr.stats.sampling_rate, fs
                )
                for tr in components.values()
            ):
                raise ValueError(
                    "Different sampling rates"
                )

            # -------------------------------------
            # Validate orientation
            # -------------------------------------

            zch = metadata["BHZ"]
            nch = metadata["BHN"]
            ech = metadata["BHE"]

            if (
                abs(zch.dip + 90) > 5
                or abs(nch.dip) > 5
                or abs(ech.dip) > 5
                or angle_error(nch.azimuth, 0) > 5
                or angle_error(ech.azimuth, 90) > 5
            ):
                raise ValueError(
                    "Nonstandard channel orientation"
                )

            # -------------------------------------
            # Response quality-control check
            # -------------------------------------

            ratios = {
                code: check_response(metadata[code])
                for code in ["BHZ", "BHN", "BHE"]
            }

            # -------------------------------------
            # Station-specific arrival estimate
            # -------------------------------------

            distance_m, azimuth, _ = gps2dist_azimuth(
                zch.latitude,
                zch.longitude,
                info["latitude"],
                info["longitude"]
            )

            distance_km = distance_m / 1000

            reference_arrival = (
                origin + distance_km / 3.5
            )

            # -------------------------------------
            # Isolate 2012 mainshock before filtering
            # -------------------------------------

            if info["cutoff"] is not None:

                st.trim(
                    endtime=info["cutoff"],
                    pad=False
                )

            # -------------------------------------
            # Instrument response removal
            # -------------------------------------

            velocity = st.copy()

            velocity.detrend("demean")
            velocity.detrend("linear")
            velocity.taper(max_percentage=0.05)

            velocity.remove_response(
                inventory=inv,
                output="VEL",
                pre_filt=(0.003, 0.005, 1.0, 2.0),
                water_level=60
            )

            velocity.filter(
                "bandpass",
                freqmin=FREQ_MIN,
                freqmax=FREQ_MAX,
                corners=4,
                zerophase=True
            )

            # -------------------------------------
            # Evaluate both standardized windows
            # -------------------------------------

            for duration, offsets in WINDOWS.items():

                start_offset, end_offset = offsets

                start = (
                    reference_arrival
                    + start_offset * 60
                )

                end = (
                    reference_arrival
                    + end_offset * 60
                )

                z = align_component(
                    velocity.select(
                        location=location,
                        channel="BHZ"
                    )[0],
                    start, end, fs
                )

                n = align_component(
                    velocity.select(
                        location=location,
                        channel="BHN"
                    )[0],
                    start, end, fs
                )

                e = align_component(
                    velocity.select(
                        location=location,
                        channel="BHE"
                    )[0],
                    start, end, fs
                )

                if not all(
                    np.isfinite(arr).all()
                    for arr in (z, n, e)
                ):
                    raise ValueError(
                        "Nonfinite corrected waveform"
                    )

                radial, transverse = rotate_ne_rt(
                    n, e, azimuth
                )

                pgv_z = peak(z)
                pgv_r = peak(radial)
                pgv_t = peak(transverse)

                stress_kpa = (
                    SHEAR_MODULUS
                    * pgv_t
                    / WAVE_SPEED
                    / 1000
                )

                measurements.append({
                    "Event": event_name,
                    "Station": station,
                    "Window_Minutes": duration,
                    "Window_Start_UTC": str(start),
                    "Window_End_UTC": str(end),
                    "Distance_km": distance_km,
                    "Response_Ratio_BHZ": ratios["BHZ"],
                    "Vertical_PGV_mm_s": pgv_z * 1000,
                    "Radial_PGV_mm_s": pgv_r * 1000,
                    "Transverse_PGV_mm_s": pgv_t * 1000,
                    "Stress_Proxy_kPa": stress_kpa
                })

                print(
                    f"  {duration}-min transverse PGV: "
                    f"{pgv_t * 1000:.5f} mm/s"
                )

        except Exception as error:

            failures.append({
                "Event": event_name,
                "Station": station,
                "Reason": str(error)
            })

            print("  FAILED:", error)


# =====================================================
# 6. SAVE MEASUREMENTS
# =====================================================

measurement_df = pd.DataFrame(measurements)

if measurement_df.empty:
    raise RuntimeError(
        "No successful measurements. "
        "Check the saved waveform files."
    )

measurement_df.to_csv(
    RESULTS / "17_standardized_station_measurements.csv",
    index=False
)

failure_df = pd.DataFrame(
    failures,
    columns=["Event", "Station", "Reason"]
)

failure_df.to_csv(
    RESULTS / "17_processing_failures.csv",
    index=False
)

# Require all 12 event/station combinations for
# the final common-station comparison.
expected = {
    (event, station, duration)
    for event in EVENT_ORDER
    for station in STATIONS
    for duration in WINDOWS
}

observed = set(
    zip(
        measurement_df["Event"],
        measurement_df["Station"],
        measurement_df["Window_Minutes"]
    )
)

missing = expected - observed

if missing:
    print("\nWARNING: Missing measurements:")
    for item in sorted(missing):
        print(item)

    print(
        "Full three-event station comparison "
        "requires resolving these omissions."
    )

# =====================================================
# 7. CALCULATE EVENT MEDIANS
# =====================================================

summary = (
    measurement_df
    .groupby(["Event", "Window_Minutes"])
    .agg(
        Stations_Used=("Station", "nunique"),
        Median_Transverse_PGV_mm_s=(
            "Transverse_PGV_mm_s", "median"
        ),
        Median_Stress_Proxy_kPa=(
            "Stress_Proxy_kPa", "median"
        )
    )
    .reset_index()
)

summary.to_csv(
    RESULTS / "17_standardized_event_summary.csv",
    index=False
)

print("\n==========================================")
print("STANDARDIZED EVENT MEDIANS")
print("==========================================")

print(summary.to_string(index=False))

# =====================================================
# 8. LOAD ALL THREE TRIGGERING TESTS
# =====================================================

test_files = {
    "Maule 2010":
        "10_maule_triggering_tests.csv",

    "Tohoku 2011":
        "05_tohoku_triggering_tests.csv",

    "Indian Ocean 2012":
        "15_indian_ocean_triggering_tests.csv"
}

test_tables = []

for event_name, filename in test_files.items():

    table = pd.read_csv(RESULTS / filename)
    table["Event"] = event_name
    test_tables.append(table)

combined_tests = pd.concat(
    test_tables, ignore_index=True
)

# Exploratory family-wise Bonferroni correction
# across 3 events x 3 thresholds x 3 windows.
n_tests = len(combined_tests)

combined_tests["Binomial_p_Adjusted_27"] = (
    combined_tests["Binomial_p"]
    * n_tests
).clip(upper=1.0)

combined_tests["Random_p_Adjusted_27"] = (
    combined_tests["Random_Date_p"]
    * n_tests
).clip(upper=1.0)

combined_tests.to_csv(
    RESULTS / "17_three_event_triggering_tests.csv",
    index=False
)

# =====================================================
# 9. FIGURE 43: THREE-EVENT STATION PGV
# =====================================================

standard = measurement_df[
    measurement_df["Window_Minutes"] == 55
].copy()

fig, ax = plt.subplots(figsize=(11, 5))

x = np.arange(len(STATIONS))
width = 0.25

for i, event in enumerate(EVENT_ORDER):

    event_df = (
        standard[standard["Event"] == event]
        .set_index("Station")
        .reindex(STATIONS)
    )

    ax.bar(
        x + (i - 1) * width,
        event_df["Transverse_PGV_mm_s"],
        width,
        label=event
    )

ax.set_xticks(x)
ax.set_xticklabels(STATIONS)

ax.set_ylabel("Transverse PGV (mm/s)")
ax.set_xlabel("Seismic station")

ax.set_title(
    "Three-Earthquake PGV Comparison "
    "(Standardized 55-Minute Windows)"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "43_three_event_station_pgv.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 10. FIGURE 44: MEDIAN STRESS PROXIES
# =====================================================

summary_55 = (
    summary[summary["Window_Minutes"] == 55]
    .set_index("Event")
    .reindex(EVENT_ORDER)
)

fig, ax = plt.subplots(figsize=(9, 5))

values = summary_55["Median_Stress_Proxy_kPa"]

ax.bar(EVENT_ORDER, values)

ax.set_ylabel("Median stress proxy (kPa)")
ax.set_title(
    "Three-Earthquake Dynamic-Stress Comparison"
)

ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "44_three_event_dynamic_stress.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 11. FIGURE 45: SEVEN-DAY COUNT CHANGES
# =====================================================

seven_day = combined_tests[
    combined_tests["Window_Days"] == 7
].copy()

thresholds = [1.6, 1.7, 1.8]

x = np.arange(len(thresholds))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 5))

for i, event in enumerate(EVENT_ORDER):

    selected = (
        seven_day[seven_day["Event"] == event]
        .set_index("Magnitude_Threshold")
        .reindex(thresholds)
    )

    ax.bar(
        x + (i - 1) * width,
        selected["Count_Difference"],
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
    "Count difference (after minus before)"
)

ax.set_title(
    "Seven-Day NMSZ Seismicity Changes "
    "After Three Distant Earthquakes"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "45_three_event_seismicity_changes.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 12. WINDOW SENSITIVITY ANALYSIS
# =====================================================

pivot = measurement_df.pivot_table(
    index=["Event", "Station"],
    columns="Window_Minutes",
    values="Transverse_PGV_mm_s"
)

# Compare shortened 45-minute window with 55 minutes.
pivot["Percent_Change_45_vs_55"] = (
    (pivot[45] - pivot[55]) / pivot[55]
) * 100

window_sensitivity = pivot.reset_index()

window_sensitivity.to_csv(
    RESULTS / "17_window_sensitivity.csv",
    index=False
)

print("\n==========================================")
print("WINDOW SENSITIVITY")
print("==========================================")

print(window_sensitivity.to_string(index=False))

# FIGURE 46
fig, ax = plt.subplots(figsize=(10, 5))

for event in EVENT_ORDER:

    selected = window_sensitivity[
        window_sensitivity["Event"] == event
    ].set_index("Station").reindex(STATIONS)

    ax.plot(
        STATIONS,
        selected["Percent_Change_45_vs_55"],
        "o-",
        label=event
    )

ax.axhline(
    0,
    linestyle="--",
    color="black",
    linewidth=0.8
)

ax.set_xlabel("Seismic station")
ax.set_ylabel("PGV change: 45 vs 55 min (%)")
ax.set_title(
    "Sensitivity of Transverse PGV "
    "to Analysis-Window Duration"
)

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "46_window_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 13. FINAL SUMMARY
# =====================================================

print("\n==========================================")
print("SCRIPT 17 COMPLETED")
print("==========================================")

print("\nFigures saved:")
print("43_three_event_station_pgv.png")
print("44_three_event_dynamic_stress.png")
print("45_three_event_seismicity_changes.png")
print("46_window_sensitivity.png")

print("\nResults saved:")
print("17_standardized_station_measurements.csv")
print("17_standardized_event_summary.csv")
print("17_three_event_triggering_tests.csv")
print("17_window_sensitivity.csv")
print("17_processing_failures.csv")

print("\nScientific cautions:")
print("- Estimated arrivals are not observed picks.")
print("- Historical instrument metadata remain")
print("  subject to independent validation.")
print("- No triggered microearthquake detection")
print("  was performed during teleseismic waves.")
print("- Catalog completeness remains provisional.")
print("- Seismicity counts may be clustered.")
print("- The stress estimates are proxies.")
print("- Tests are exploratory, not proof of")
print("  either triggering or its absence.")
