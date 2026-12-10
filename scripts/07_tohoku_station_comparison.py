#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 02:37:19 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from obspy import UTCDateTime, read, read_inventory
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from obspy.signal.rotate import rotate_ne_rt

# ====================================================
# 1. PROJECT DIRECTORIES
# ====================================================

PROJECT = Path(
    "/Users/asakib/Documents/First Semester/"
    "Global Seismology/Project"
)

DATA = PROJECT / "data" / "tohoku_waveforms"
FIGURES = PROJECT / "figures"
RESULTS = PROJECT / "results"

for folder in [DATA, FIGURES, RESULTS]:
    folder.mkdir(parents=True, exist_ok=True)

client = Client("EARTHSCOPE")

# ====================================================
# 2. EVENT INFORMATION
# ====================================================

origin = UTCDateTime("2011-03-11T05:46:24")

event_lat = 38.297
event_lon = 142.373

download_start = origin
download_end = origin + 3 * 3600

# Original window used in Script 06
original_start = UTCDateTime("2011-03-11T06:25:00")

# Earlier start for sensitivity check
expanded_start = UTCDateTime("2011-03-11T06:20:00")

analysis_end = UTCDateTime("2011-03-11T07:15:00")

freq_min = 0.02
freq_max = 0.10

shear_modulus = 30e9
phase_velocity = 3500.0

# Include PVMO and PBMO, then try up to 3 more stations.
max_stations = 5
core_stations = ["PVMO", "PBMO"]

# ====================================================
# 3. DISCOVER HISTORICAL STATIONS
# ====================================================

print("\n======================================")
print("DISCOVERING NM BROADBAND STATIONS")
print("======================================")

# Station channel metadata as it existed in 2011
station_inventory = client.get_stations(
    network="NM",
    channel="BH?",
    starttime=origin,
    endtime=origin + 60,
    minlatitude=35.0,
    maxlatitude=38.0,
    minlongitude=-91.5,
    maxlongitude=-88.0,
    level="channel"
)

# A preliminary list: the same location must contain
# three cardinal BH components.
candidates = []

for network in station_inventory:
    for station in network:

        locations = {}

        for channel in station.channels:
            loc = channel.location_code or ""

            locations.setdefault(loc, set())
            locations[loc].add(channel.code)

        for loc, channels in locations.items():

            required = {"BHZ", "BHN", "BHE"}

            if required.issubset(channels):
                candidates.append({
                    "Station": station.code,
                    "Location": loc,
                    "Latitude": station.latitude,
                    "Longitude": station.longitude
                })

candidates_df = pd.DataFrame(candidates)

# Avoid duplicate entries
if len(candidates_df):
    candidates_df = candidates_df.drop_duplicates(
        subset=["Station", "Location"]
    )

print("\nStations with BHZ, BHN, BHE metadata:")
print(candidates_df.to_string(index=False))

candidates_df.to_csv(
    RESULTS / "07_station_candidates.csv",
    index=False
)

# Process our original two stations first.
selected = []

for sta in core_stations:
    matches = [
        row for row in candidates
        if row["Station"] == sta
    ]
    if matches:
        selected.append(matches[0])

# Add remaining candidate stations.
other_candidates = [
    row for row in candidates
    if row["Station"] not in core_stations
]

# Rank remaining candidates by distance to an
# approximate center of the study region.
center_lat = 36.5
center_lon = -89.75

def center_distance(row):
    distance, _, _ = gps2dist_azimuth(
        center_lat,
        center_lon,
        row["Latitude"],
        row["Longitude"]
    )
    return distance

other_candidates.sort(key=center_distance)

# Try candidates sequentially until we obtain
# up to five usable station results.
station_queue = selected + other_candidates

# ====================================================
# 4. COMMON-TIME-GRID FUNCTION
# ====================================================

def align_component(trace, start, end, fs):

    duration = end - start
    n_samples = int(round(duration * fs)) + 1

    target_times = np.arange(n_samples) / fs

    original_times = (
        trace.stats.starttime - start
        + np.arange(trace.stats.npts)
        / trace.stats.sampling_rate
    )

    if (
        target_times[0] < original_times[0] - 1e-6
        or target_times[-1] > original_times[-1] + 1e-6
    ):
        raise ValueError(
            f"{trace.id}: insufficient time coverage"
        )

    return np.interp(
        target_times,
        original_times,
        trace.data
    )


# ====================================================
# 5. STATION PROCESSING
# ====================================================

results = []
failed = []
processed_names = set()

for item in station_queue:

    if len(results) >= max_stations:
        break

    sta = item["Station"]
    loc = item["Location"]

    if sta in processed_names:
        continue

    print("\n======================================")
    print("PROCESSING:", sta, "Location:", repr(loc))
    print("======================================")

    try:

        # ----------------------------------------
        # Load saved data, or download if missing
        # ----------------------------------------

        raw_file = DATA / f"{sta}_raw.mseed"
        xml_file = DATA / f"{sta}_response.xml"

        # Reuse Script 06 files for the original
        # stations. New stations use downloads.
        if sta in core_stations and (
            raw_file.exists() and xml_file.exists()
        ):

            st = read(str(raw_file))
            inv = read_inventory(str(xml_file))
            print("Loaded locally saved data.")

        else:

            st = client.get_waveforms(
                network="NM",
                station=sta,
                location=loc if loc else "--",
                channel="BH?",
                starttime=download_start,
                endtime=download_end
            )

            inv = client.get_stations(
                network="NM",
                station=sta,
                location=loc if loc else "--",
                channel="BH?",
                starttime=origin,
                endtime=origin + 60,
                level="response"
            )

            print("Downloaded waveform and metadata.")

        # ----------------------------------------
        # Check components and data continuity
        # ----------------------------------------

        component_traces = {}

        for channel in ["BHZ", "BHN", "BHE"]:

            matching = st.select(
                station=sta,
                location=loc,
                channel=channel
            )

            if len(matching) != 1:
                raise ValueError(
                    f"{channel}: found {len(matching)} traces"
                )

            component_traces[channel] = matching[0]

        if st.get_gaps():
            raise ValueError("Gaps/overlaps detected")

        fs = component_traces["BHZ"].stats.sampling_rate

        if any(
            not np.isclose(tr.stats.sampling_rate, fs)
            for tr in component_traces.values()
        ):
            raise ValueError("Sampling rates differ")

        # Inspect channel orientation metadata.
        # This code assumes BHN and BHE are actually
        # oriented North and East.
        station_metadata = inv.select(
            station=sta,
            location=loc,
            time=origin
        )

        if not len(station_metadata):
            raise ValueError("Missing historical metadata")

        channels = station_metadata[0][0].channels

        metadata_by_name = {
            ch.code: ch for ch in channels
            if ch.location_code == loc
        }

        for name in ["BHZ", "BHN", "BHE"]:
            if name not in metadata_by_name:
                raise ValueError(
                    f"Missing {name} orientation metadata"
                )

        ch_z = metadata_by_name["BHZ"]
        ch_n = metadata_by_name["BHN"]
        ch_e = metadata_by_name["BHE"]

        def az_diff(a, b):
            return abs((a - b + 180) % 360 - 180)

        if (
            az_diff(ch_n.azimuth, 0) > 5
            or az_diff(ch_e.azimuth, 90) > 5
            or abs(ch_z.dip + 90) > 5
        ):
            raise ValueError(
                "Nonstandard component orientation; "
                "requires a general orientation rotation"
            )

        # ----------------------------------------
        # Save downloaded data after validation
        # ----------------------------------------

        if not raw_file.exists():
            st.write(str(raw_file), format="MSEED")

        if not xml_file.exists():
            inv.write(str(xml_file), format="STATIONXML")

        # Record instrument metadata
        sensor_z = getattr(ch_z, "sensor", None)

        sensor_name = (
            sensor_z.description
            if sensor_z is not None
            else None
        )

        if not sensor_name:
            sensor_name = "Not specified"

        # ----------------------------------------
        # Instrument response correction
        # ----------------------------------------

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

        filtered = velocity.copy()

        filtered.filter(
            "bandpass",
            freqmin=freq_min,
            freqmax=freq_max,
            corners=4,
            zerophase=True
        )

        # ----------------------------------------
        # Align over the expanded window
        # ----------------------------------------

        z = align_component(
            filtered.select(channel="BHZ")[0],
            expanded_start, analysis_end, fs
        )

        n = align_component(
            filtered.select(channel="BHN")[0],
            expanded_start, analysis_end, fs
        )

        e = align_component(
            filtered.select(channel="BHE")[0],
            expanded_start, analysis_end, fs
        )

        sta_lat = station_metadata[0][0].latitude
        sta_lon = station_metadata[0][0].longitude

        distance, azimuth, _ = gps2dist_azimuth(
            sta_lat, sta_lon, event_lat, event_lon
        )

        radial, transverse = rotate_ne_rt(
            n, e, azimuth
        )

        # ----------------------------------------
        # Compare analysis-window selections
        # ----------------------------------------

        seconds = np.arange(len(z)) / fs

        original_offset = (
            original_start - expanded_start
        )

        early = seconds < original_offset
        original = seconds >= original_offset

        def peak(x):
            return float(np.max(np.abs(x)))

        full_z = peak(z)
        full_t = peak(transverse)

        original_z = peak(z[original])
        original_t = peak(transverse[original])

        early_z = peak(z[early])
        early_t = peak(transverse[early])

        # Time of transverse PGV in expanded window
        t_peak = seconds[np.argmax(
            np.abs(transverse)
        )] / 60

        stress_kpa = (
            shear_modulus * full_t
            / phase_velocity / 1000
        )

        # ----------------------------------------
        # Store numerical measurements
        # ----------------------------------------

        results.append({
            "Station": sta,
            "Location": loc,
            "Sensor_Description": sensor_name,
            "Distance_km": distance / 1000,
            "Vertical_PGV_Expanded_mm_s": full_z * 1000,
            "Transverse_PGV_Expanded_mm_s":
                full_t * 1000,
            "Vertical_PGV_Original_mm_s":
                original_z * 1000,
            "Transverse_PGV_Original_mm_s":
                original_t * 1000,
            "Early_Vertical_PGV_mm_s":
                early_z * 1000,
            "Early_Transverse_PGV_mm_s":
                early_t * 1000,
            "Transverse_Peak_Minutes_From_0620":
                t_peak,
            "Stress_Proxy_kPa": stress_kpa
        })

        processed_names.add(sta)

        print("Sensor:", sensor_name)
        print("Distance:", round(distance / 1000, 2), "km")
        print("Expanded transverse PGV:",
              round(full_t * 1000, 4), "mm/s")
        print("Original transverse PGV:",
              round(original_t * 1000, 4), "mm/s")
        print("Early transverse PGV:",
              round(early_t * 1000, 4), "mm/s")
        print("Stress proxy:",
              round(stress_kpa, 3), "kPa")

        # ----------------------------------------
        # Figure: expanded velocity window
        # ----------------------------------------

        minutes = seconds / 60

        fig, axes = plt.subplots(
            2, 1, figsize=(10, 6), sharex=True
        )

        axes[0].plot(minutes, z * 1000, lw=0.8)
        axes[1].plot(
            minutes, transverse * 1000, lw=0.8
        )

        for ax in axes:
            ax.axvline(
                5, color="red", linestyle="--",
                label="Original 06:25 start"
            )
            ax.grid(alpha=0.25)

        axes[0].set_ylabel("Vertical velocity (mm/s)")
        axes[1].set_ylabel("Transverse velocity (mm/s)")
        axes[1].set_xlabel(
            "Minutes since 06:20 UTC"
        )
        axes[0].set_title(
            f"{sta}: Expanded Tohoku Wave Window"
        )
        axes[0].legend()

        fig.tight_layout()

        fig.savefig(
            FIGURES / f"16_{sta}_expanded_wave_window.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()

    except Exception as error:

        failed.append({
            "Station": sta,
            "Location": loc,
            "Reason": str(error)
        })

        print("Skipped:", sta, "-", error)

# ====================================================
# 6. STATION COMPARISON AND RESULTS
# ====================================================

if results:

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        RESULTS / "07_tohoku_station_comparison.csv",
        index=False
    )

    print("\n======================================")
    print("TOHOKU STATION COMPARISON")
    print("======================================")
    print(comparison.to_string(index=False))

    # Summary chart
    names = comparison["Station"]

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(names))
    width = 0.35

    ax.bar(
        x - width / 2,
        comparison["Vertical_PGV_Expanded_mm_s"],
        width, label="Vertical"
    )

    ax.bar(
        x + width / 2,
        comparison["Transverse_PGV_Expanded_mm_s"],
        width, label="Transverse"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Peak ground velocity (mm/s)")
    ax.set_title(
        "2011 Tohoku: Expanded-Window PGV Comparison"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "17_tohoku_station_pgv_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # Report median transverse stress proxy
    median_stress = comparison["Stress_Proxy_kPa"].median()

    print("\nMedian transverse stress proxy:",
          round(median_stress, 3), "kPa")

if failed:

    failures = pd.DataFrame(failed)

    failures.to_csv(
        RESULTS / "07_station_failures.csv",
        index=False
    )

    print("\nSTATIONS REQUIRING REVIEW")
    print(failures.to_string(index=False))

print("\n======================================")
print("SCRIPT 07 COMPLETED")
print("======================================")
