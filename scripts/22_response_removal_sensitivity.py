#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 10:34:08 2026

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
# SCRIPT 22: RESPONSE REMOVAL SENSITIVITY AUDIT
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

# All settings use the same 0.02-0.10 Hz band.
SETTINGS = {
    "Baseline_WL60": {
        "water_level": 60,
        "pre_filt": (0.003, 0.005, 1.0, 2.0)
    },
    "WL40": {
        "water_level": 40,
        "pre_filt": (0.003, 0.005, 1.0, 2.0)
    },
    "WL80": {
        "water_level": 80,
        "pre_filt": (0.003, 0.005, 1.0, 2.0)
    },
    "Alternative_PreFilter": {
        "water_level": 60,
        "pre_filt": (0.005, 0.008, 0.5, 0.8)
    }
}

STATIONS = {
    "PVMO": "",
    "PBMO": "",
    "UTMT": "01",
    "SIUC": ""
}

EVENTS = {
    "Maule 2010": {
        "origin": "2010-02-27T06:34:11",
        "latitude": -36.122,
        "longitude": -72.898,
        "folder": "maule_waveforms"
    },
    "Tohoku 2011": {
        "origin": "2011-03-11T05:46:24",
        "latitude": 38.297,
        "longitude": 142.373,
        "folder": "tohoku_waveforms"
    },
    "Indian Ocean 2012": {
        "origin": "2012-04-11T08:38:36",
        "latitude": 2.327,
        "longitude": 93.063,
        "folder": "sumatra_2012_waveforms"
    }
}

# Use the same arrival-centered 55-minute
# interval as the preceding audit.
START_OFFSET = -15 * 60
END_OFFSET = 40 * 60

rows = []
sensor_rows = []
failures = []


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def station_files(event, station, location):

    folder = DATA / EVENTS[event]["folder"]

    tag = station if not location else (
        f"{station}_{location}"
    )

    raw_file = folder / f"{tag}_raw.mseed"
    xml_file = folder / f"{tag}_response.xml"

    if not raw_file.exists():
        raise FileNotFoundError(raw_file)

    if not xml_file.exists():
        raise FileNotFoundError(xml_file)

    return raw_file, xml_file


def selected_channel(inv, station, location, code, time):

    selected = inv.select(
        network="NM",
        station=station,
        location=location,
        channel=code,
        time=time
    )

    channels = [
        ch for network in selected
        for sta in network
        for ch in sta.channels
        if ch.code == code
        and ch.location_code == location
    ]

    if len(channels) != 1:
        raise ValueError(
            f"{code}: expected one historical channel, "
            f"found {len(channels)}"
        )

    return channels[0]


def sensor_value(sensor, field):

    if sensor is None:
        return ""

    value = getattr(sensor, field, None)

    return str(value) if value is not None else ""


def align_trace(trace, start, end, fs):

    # Interpolate sub-sample time offsets without
    # assuming all components start at the same time.

    npts = int(round((end - start) * fs)) + 1

    target = np.arange(npts) / fs

    source = (
        float(trace.stats.starttime - start)
        + np.arange(trace.stats.npts)
        / trace.stats.sampling_rate
    )

    if target[0] < source[0] - 1e-6:
        raise ValueError("Trace starts too late.")

    if target[-1] > source[-1] + 1e-6:
        raise ValueError("Trace ends too early.")

    return np.interp(
        target, source, trace.data
    )


def calculate_pgv(raw, inventory, start, end,
                  back_azimuth, setting):

    # Work on a copy; never alter raw data.
    velocity = raw.copy()

    velocity.detrend("demean")
    velocity.detrend("linear")
    velocity.taper(max_percentage=0.05)

    velocity.remove_response(
        inventory=inventory,
        output="VEL",
        water_level=setting["water_level"],
        pre_filt=setting["pre_filt"]
    )

    velocity.filter(
        "bandpass",
        freqmin=0.02,
        freqmax=0.10,
        corners=4,
        zerophase=True
    )

    north_trace = velocity.select(channel="BHN")[0]
    east_trace = velocity.select(channel="BHE")[0]

    fs = float(north_trace.stats.sampling_rate)

    if not np.isclose(
        east_trace.stats.sampling_rate, fs
    ):
        raise ValueError("Sampling rates differ.")

    north = align_trace(
        north_trace, start, end, fs
    )

    east = align_trace(
        east_trace, start, end, fs
    )

    radial, transverse = rotate_ne_rt(
        north, east, back_azimuth
    )

    return float(
        np.max(np.abs(transverse)) * 1000
    )


# =====================================================
# MAIN ANALYSIS
# =====================================================

for event_name, event in EVENTS.items():

    origin = UTCDateTime(event["origin"])

    print("\n" + "=" * 55)
    print("EVENT:", event_name)
    print("=" * 55)

    for station, default_location in STATIONS.items():

        location = default_location

        if (
            event_name == "Indian Ocean 2012"
            and station == "SIUC"
        ):
            location = "00"

        print("\nSTATION:", station)

        try:

            raw_path, xml_path = station_files(
                event_name, station, location
            )

            raw = read(str(raw_path))
            inv = read_inventory(str(xml_path))

            raw = raw.select(
                network="NM",
                station=station,
                location=location
            )

            for channel in ["BHZ", "BHN", "BHE"]:
                if len(raw.select(channel=channel)) != 1:
                    raise ValueError(
                        f"Missing or multiple {channel} traces"
                    )

            if raw.get_gaps():
                raise ValueError(
                    "Waveform gaps or overlaps found"
                )

            ch = selected_channel(
                inv, station, location, "BHZ", origin
            )

            north_ch = selected_channel(
                inv, station, location, "BHN", origin
            )

            east_ch = selected_channel(
                inv, station, location, "BHE", origin
            )

            # Confirm ordinary Z/N/E orientation.
            def angle_error(a, expected):
                return abs(
                    (a - expected + 180) % 360 - 180
                )

            orientation_ok = (
                abs(ch.dip + 90) <= 5
                and abs(north_ch.dip) <= 5
                and abs(east_ch.dip) <= 5
                and angle_error(north_ch.azimuth, 0) <= 5
                and angle_error(east_ch.azimuth, 90) <= 5
            )

            if not orientation_ok:
                raise ValueError(
                    "Nonstandard sensor orientation"
                )

            sensor = ch.sensor

            sensor_info = {
                "Event": event_name,
                "Station": station,
                "Location": location,
                "Sensor_Description":
                    sensor_value(sensor, "description"),
                "Sensor_Model":
                    sensor_value(sensor, "model"),
                "Sensor_Manufacturer":
                    sensor_value(sensor, "manufacturer"),
                "Sensor_Type":
                    sensor_value(sensor, "type"),
                "Sensor_Serial":
                    sensor_value(sensor, "serial_number"),
                "Epoch_Start": str(ch.start_date),
                "Epoch_End": str(ch.end_date)
            }

            sensor_rows.append(sensor_info)

            print("Model:",
                  sensor_info["Sensor_Model"] or "Not specified")

            print("Manufacturer:",
                  sensor_info["Sensor_Manufacturer"]
                  or "Not specified")

            print("Epoch:",
                  sensor_info["Epoch_Start"],
                  "to",
                  sensor_info["Epoch_End"])

            # Distance from station to earthquake.
            distance_m, azimuth, _ = gps2dist_azimuth(
                ch.latitude,
                ch.longitude,
                event["latitude"],
                event["longitude"]
            )

            # azimuth points from station toward
            # earthquake: the rotation back-azimuth.
            distance_km = distance_m / 1000

            estimated_arrival = (
                origin + distance_km / 3.5
            )

            window_start = (
                estimated_arrival + START_OFFSET
            )

            window_end = (
                estimated_arrival + END_OFFSET
            )

            # Avoid including the 2012 Mw 8.2
            # aftershock in the deconvolution data.
            if event_name == "Indian Ocean 2012":
                raw.trim(
                    endtime=UTCDateTime(
                        "2012-04-11T10:40:00"
                    ),
                    pad=False
                )

                if window_end >= UTCDateTime(
                    "2012-04-11T10:40:00"
                ):
                    raise ValueError(
                        "Window crosses 2012 cutoff."
                    )

            for setting_name, setting in SETTINGS.items():

                pgv = calculate_pgv(
                    raw,
                    inv,
                    window_start,
                    window_end,
                    azimuth,
                    setting
                )

                rows.append({
                    "Event": event_name,
                    "Station": station,
                    "Setting": setting_name,
                    "Water_Level": setting["water_level"],
                    "Pre_Filter": str(
                        setting["pre_filt"]
                    ),
                    "PGV_mm_s": pgv
                })

                print(
                    f"{setting_name}: "
                    f"{pgv:.6f} mm/s"
                )

        except Exception as exc:

            print("FAILED:", exc)

            failures.append({
                "Event": event_name,
                "Station": station,
                "Error": str(exc)
            })


# =====================================================
# SAVE HISTORICAL SENSOR INFORMATION
# =====================================================

sensor_df = pd.DataFrame(sensor_rows)

sensor_df.to_csv(
    RESULTS / "22_historical_sensor_identification.csv",
    index=False
)

failure_df = pd.DataFrame(failures)

failure_df.to_csv(
    RESULTS / "22_processing_failures.csv",
    index=False
)

if not rows:
    raise RuntimeError(
        "No PGV measurements were completed."
    )

pgv_df = pd.DataFrame(rows)

# =====================================================
# BASELINE RELATIVE CHANGES
# =====================================================

baseline = (
    pgv_df[
        pgv_df["Setting"] == "Baseline_WL60"
    ][["Event", "Station", "PGV_mm_s"]]
    .rename(columns={
        "PGV_mm_s": "Baseline_PGV_mm_s"
    })
)

pgv_df = pgv_df.merge(
    baseline,
    on=["Event", "Station"],
    how="left"
)

pgv_df["Percent_Change"] = (
    100 * (
        pgv_df["PGV_mm_s"]
        / pgv_df["Baseline_PGV_mm_s"] - 1
    )
)

pgv_df.to_csv(
    RESULTS / "22_response_removal_sensitivity.csv",
    index=False
)

# =====================================================
# EVENT MEDIANS
# =====================================================

event_medians = (
    pgv_df.groupby(
        ["Event", "Setting"]
    ).agg(
        Median_PGV_mm_s=("PGV_mm_s", "median"),
        Stations_Used=("Station", "nunique")
    )
    .reset_index()
)

baseline_medians = (
    event_medians[
        event_medians["Setting"] == "Baseline_WL60"
    ][["Event", "Median_PGV_mm_s"]]
    .rename(columns={
        "Median_PGV_mm_s":
            "Baseline_Median_PGV_mm_s"
    })
)

event_medians = event_medians.merge(
    baseline_medians,
    on="Event",
    how="left"
)

event_medians["Percent_Change"] = (
    100 * (
        event_medians["Median_PGV_mm_s"]
        / event_medians["Baseline_Median_PGV_mm_s"]
        - 1
    )
)

event_medians.to_csv(
    RESULTS / "22_event_median_sensitivity.csv",
    index=False
)

# =====================================================
# FIGURE 58: STATION-LEVEL PERCENT CHANGES
# =====================================================

alternatives = [
    "WL40", "WL80", "Alternative_PreFilter"
]

fig, axes = plt.subplots(
    1, 3, figsize=(15, 4.5), sharey=True
)

for ax, event in zip(axes, EVENTS):

    subset = pgv_df[
        pgv_df["Event"] == event
    ]

    for setting in alternatives:

        values = (
            subset[
                subset["Setting"] == setting
            ]
            .set_index("Station")
            .reindex(list(STATIONS.keys()))
        )

        ax.plot(
            list(STATIONS.keys()),
            values["Percent_Change"],
            "o-",
            label=setting
        )

    ax.axhline(
        0, color="black",
        linestyle="--",
        linewidth=0.8
    )

    ax.set_title(event)
    ax.set_xlabel("Station")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

axes[0].set_ylabel(
    "PGV change relative to baseline (%)"
)

fig.suptitle(
    "Response-Removal Sensitivity by Station"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "58_response_removal_station_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# FIGURE 59: EVENT MEDIAN PGV
# =====================================================

fig, ax = plt.subplots(figsize=(10, 5))

order = list(EVENTS.keys())
x = np.arange(len(order))

setting_order = list(SETTINGS.keys())
width = 0.19

for i, setting in enumerate(setting_order):

    sub = (
        event_medians[
            event_medians["Setting"] == setting
        ]
        .set_index("Event")
        .reindex(order)
    )

    ax.bar(
        x + (i - 1.5) * width,
        sub["Median_PGV_mm_s"],
        width,
        label=setting
    )

ax.set_xticks(x)
ax.set_xticklabels(order)

ax.set_ylabel("Median transverse PGV (mm/s)")
ax.set_title(
    "Response Removal Settings: "
    "Three-Event PGV Comparison"
)

ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "59_response_removal_event_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# FINAL OUTPUT
# =====================================================

print("\n" + "=" * 60)
print("SCRIPT 22: FINAL RESULTS")
print("=" * 60)

print("\nHISTORICAL SENSOR INFORMATION")
print(sensor_df.to_string(index=False))

print("\nEVENT MEDIAN SENSITIVITY")
print(event_medians.to_string(index=False))

print("\nPROCESSING FAILURES:", len(failure_df))

if not failure_df.empty:
    print(failure_df.to_string(index=False))

print("\nOutput figures:")
print("58_response_removal_station_sensitivity.png")
print("59_response_removal_event_comparison.png")

print("\nOutput CSV files:")
print("22_historical_sensor_identification.csv")
print("22_response_removal_sensitivity.csv")
print("22_event_median_sensitivity.csv")
print("22_processing_failures.csv")

print("\nIMPORTANT:")
print("- Instrument models may be absent from XML.")
print("- No response gains were manually modified.")
print("- Frequency band remains 0.02-0.10 Hz.")
print("- All results are deconvolution sensitivity")
print("  tests, not independent calibration.")
