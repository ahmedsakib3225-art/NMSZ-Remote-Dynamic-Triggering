#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 03:31:56 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from obspy.signal.rotate import rotate_ne_rt

# =====================================================
# 1. PROJECT DIRECTORIES
# =====================================================

PROJECT = Path(
    "/Users/asakib/Documents/First Semester/"
    "Global Seismology/Project"
)

DATA = PROJECT / "data" / "maule_waveforms"
FIGURES = PROJECT / "figures"
RESULTS = PROJECT / "results"

for folder in (DATA, FIGURES, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)

client = Client("EARTHSCOPE")

# =====================================================
# 2. MAULE EVENT AND ANALYSIS SETTINGS
# =====================================================

origin = UTCDateTime("2010-02-27T06:34:11")
event_lat = -36.122
event_lon = -72.898

# Extended waveform to reduce filter-edge effects
download_start = origin
download_end = origin + 3 * 3600

# Broad candidate surface-wave interval
# To be checked against the observed waveform
window_start = UTCDateTime("2010-02-27T06:55:00")
window_end = UTCDateTime("2010-02-27T08:15:00")

freq_min = 0.02
freq_max = 0.10

shear_modulus = 30e9       # Pa
phase_velocity = 3500.0    # m/s

max_stations = 5

results = []
failures = []

# =====================================================
# 3. DISCOVER STATIONS OPERATING DURING MAULE
# =====================================================

print("\n======================================")
print("DISCOVERING 2010 NM BROADBAND STATIONS")
print("======================================")

inventory = client.get_stations(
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

candidates = []

for network in inventory:
    for station in network:

        locations = {}

        for ch in station.channels:
            loc = ch.location_code or ""
            locations.setdefault(loc, set()).add(ch.code)

        for loc, available in locations.items():
            if {"BHZ", "BHN", "BHE"}.issubset(available):
                candidates.append({
                    "Station": station.code,
                    "Location": loc,
                    "Latitude": station.latitude,
                    "Longitude": station.longitude
                })

candidates = pd.DataFrame(candidates).drop_duplicates(
    subset=["Station", "Location"]
)

if candidates.empty:
    raise RuntimeError(
        "No eligible three-component stations found. "
        "Check the historical network metadata."
    )

# Prefer stations previously investigated.
preferred = {
    "SIUC": 0,
    "UTMT": 1,
    "FVM": 2,
    "PVMO": 3,
    "PBMO": 4,
    "MPH": 99
}

candidates["Priority"] = candidates["Station"].map(
    preferred
).fillna(10)

candidates = candidates.sort_values(
    ["Priority", "Station"]
).reset_index(drop=True)

print(candidates.to_string(index=False))

candidates.to_csv(
    RESULTS / "12_maule_station_candidates.csv",
    index=False
)

# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def align_component(trace, start, end, fs):
    """
    Interpolate onto the same time grid.
    Reject missing coverage; no extrapolation.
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
        raise ValueError("Insufficient waveform coverage")

    return np.interp(target, original, trace.data)


def get_channel_metadata(inv, sta, loc, code):
    selected = inv.select(
        network="NM",
        station=sta,
        location=loc,
        channel=code,
        time=origin
    )

    channels = [
        ch
        for net in selected
        for station in net
        for ch in station.channels
        if ch.code == code
        and ch.location_code == loc
        and (ch.start_date is None
             or ch.start_date <= origin)
        and (ch.end_date is None
             or origin < ch.end_date)
    ]

    if len(channels) != 1:
        raise ValueError(
            f"Expected one historical {code} response; "
            f"found {len(channels)}"
        )

    return channels[0]


def check_response(ch):
    """
    Compare evaluated response magnitude with
    the stated overall instrument sensitivity
    at the sensitivity reference frequency.
    """

    resp = ch.response
    sensitivity = resp.instrument_sensitivity

    f = sensitivity.frequency
    reported = sensitivity.value

    if not f or not reported or reported <= 0:
        raise ValueError("Invalid reported sensitivity")

    evaluated = abs(
        resp.get_evalresp_response_for_frequencies(
            [f],
            output="VEL"
        )[0]
    )

    ratio = evaluated / reported

    if not np.isfinite(ratio):
        raise ValueError("Nonfinite response ratio")

    # Conservative QC screen: investigate stations
    # with deviations greater than 20 percent.
    if not (0.8 <= ratio <= 1.2):
        raise ValueError(
            f"Response sensitivity mismatch: {ratio:.5g}"
        )

    return ratio


def azimuth_error(a, b):
    return abs((a - b + 180) % 360 - 180)


# =====================================================
# 5. PROCESS HISTORICAL STATIONS
# =====================================================

for _, station_row in candidates.iterrows():

    if len(results) >= max_stations:
        break

    sta = station_row["Station"]
    loc = station_row["Location"]

    print("\n======================================")
    print("PROCESSING:", sta, "LOCATION:", repr(loc))
    print("======================================")

    try:
        # ----------------------------------------
        # Download three-component waveforms
        # ----------------------------------------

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

        traces = {}
        metadata = {}

        for code in ["BHZ", "BHN", "BHE"]:

            matching = st.select(
                location=loc,
                channel=code
            )

            if len(matching) != 1:
                raise ValueError(
                    f"{code}: found {len(matching)} traces"
                )

            traces[code] = matching[0]
            metadata[code] = get_channel_metadata(
                inv, sta, loc, code
            )

        # Check data continuity
        if st.get_gaps():
            raise ValueError("Waveform gaps/overlaps")

        fs = traces["BHZ"].stats.sampling_rate

        if any(
            not np.isclose(tr.stats.sampling_rate, fs)
            for tr in traces.values()
        ):
            raise ValueError("Different sample rates")

        # ----------------------------------------
        # Check orientation and sensitivity
        # ----------------------------------------

        z_ch = metadata["BHZ"]
        n_ch = metadata["BHN"]
        e_ch = metadata["BHE"]

        if (
            abs(z_ch.dip + 90) > 5
            or azimuth_error(n_ch.azimuth, 0) > 5
            or azimuth_error(e_ch.azimuth, 90) > 5
            or abs(n_ch.dip) > 5
            or abs(e_ch.dip) > 5
        ):
            raise ValueError(
                "Nonstandard orientation requires "
                "additional rotation"
            )

        response_ratios = {
            code: check_response(metadata[code])
            for code in ["BHZ", "BHN", "BHE"]
        }

        print("Response checks:", response_ratios)

        # ----------------------------------------
        # Save original records and metadata
        # ----------------------------------------

        file_tag = f"{sta}_{loc}" if loc else sta

        st.write(
            str(DATA / f"{file_tag}_raw.mseed"),
            format="MSEED"
        )

        inv.write(
            str(DATA / f"{file_tag}_response.xml"),
            format="STATIONXML"
        )

        # ----------------------------------------
        # Remove instrument response
        # ----------------------------------------

        vel = st.copy()
        vel.detrend("demean")
        vel.detrend("linear")
        vel.taper(max_percentage=0.05)

        vel.remove_response(
            inventory=inv,
            output="VEL",
            pre_filt=(0.003, 0.005, 1.0, 2.0),
            water_level=60
        )

        vel.filter(
            "bandpass",
            freqmin=freq_min,
            freqmax=freq_max,
            corners=4,
            zerophase=True
        )

        z = align_component(
            vel.select(channel="BHZ")[0],
            window_start, window_end, fs
        )

        n = align_component(
            vel.select(channel="BHN")[0],
            window_start, window_end, fs
        )

        e = align_component(
            vel.select(channel="BHE")[0],
            window_start, window_end, fs
        )

        # ----------------------------------------
        # Station distance and horizontal rotation
        # ----------------------------------------

        sta_lat = z_ch.latitude
        sta_lon = z_ch.longitude

        distance_m, azimuth, _ = gps2dist_azimuth(
            sta_lat, sta_lon,
            event_lat, event_lon
        )

        radial, transverse = rotate_ne_rt(
            n, e, azimuth
        )

        # ----------------------------------------
        # Surface-wave arrival estimates
        # ----------------------------------------

        distance_km = distance_m / 1000

        fast = origin + distance_km / 4.5
        slow = origin + distance_km / 3.0

        # ----------------------------------------
        # Peak ground velocity
        # ----------------------------------------

        pgv_z = np.max(np.abs(z))
        pgv_r = np.max(np.abs(radial))
        pgv_t = np.max(np.abs(transverse))

        # Approximate transverse stress proxy
        stress_kpa = (
            shear_modulus * pgv_t
            / phase_velocity / 1000
        )

        # Peak time relative to analysis start
        peak_index = np.argmax(np.abs(transverse))
        peak_time = (
            window_start + peak_index / fs
        )

        print("Distance:", round(distance_km, 2), "km")
        print("Fast arrival:", fast)
        print("Slow arrival:", slow)
        print("Vertical PGV:",
              round(pgv_z * 1000, 5), "mm/s")
        print("Transverse PGV:",
              round(pgv_t * 1000, 5), "mm/s")
        print("Stress proxy:",
              round(stress_kpa, 3), "kPa")

        # ----------------------------------------
        # Save station measurements
        # ----------------------------------------

        results.append({
            "Station": sta,
            "Location": loc,
            "Distance_km": distance_km,
            "Response_Ratio_BHZ":
                response_ratios["BHZ"],
            "Response_Ratio_BHN":
                response_ratios["BHN"],
            "Response_Ratio_BHE":
                response_ratios["BHE"],
            "Fast_Arrival_UTC": str(fast),
            "Slow_Arrival_UTC": str(slow),
            "Vertical_PGV_mm_s": pgv_z * 1000,
            "Radial_PGV_mm_s": pgv_r * 1000,
            "Transverse_PGV_mm_s": pgv_t * 1000,
            "Transverse_Peak_UTC": str(peak_time),
            "Stress_Proxy_kPa": stress_kpa
        })

        # ----------------------------------------
        # Figure: station waveforms
        # ----------------------------------------

        minutes = np.arange(len(z)) / fs / 60

        fig, axes = plt.subplots(
            2, 1, figsize=(11, 6), sharex=True
        )

        axes[0].plot(
            minutes, z * 1000, linewidth=0.8
        )

        axes[1].plot(
            minutes, transverse * 1000,
            linewidth=0.8
        )

        # Estimated surface-wave arrival interval
        fast_min = (fast - window_start) / 60
        slow_min = (slow - window_start) / 60

        for ax in axes:
            ax.axvspan(
                fast_min, slow_min,
                color="gray", alpha=0.15
            )
            ax.grid(alpha=0.25)

        axes[0].set_ylabel("Vertical velocity (mm/s)")
        axes[1].set_ylabel(
            "Transverse velocity (mm/s)"
        )
        axes[1].set_xlabel(
            "Minutes since 06:55 UTC"
        )

        axes[0].set_title(
            f"{sta}: Maule Surface-Wave Window"
        )

        fig.tight_layout()

        fig.savefig(
            FIGURES /
            f"29_maule_{file_tag}_waveforms.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()

    except Exception as error:

        print("STATION SKIPPED:", sta, error)

        failures.append({
            "Station": sta,
            "Location": loc,
            "Reason": str(error)
        })

# =====================================================
# 6. SAVE RESULTS AND COMPARISON FIGURE
# =====================================================

if results:

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        RESULTS / "12_maule_pgv_dynamic_stress.csv",
        index=False
    )

    print("\n======================================")
    print("MAULE STATION RESULTS")
    print("======================================")

    print(result_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(result_df))
    width = 0.35

    ax.bar(
        x - width / 2,
        result_df["Vertical_PGV_mm_s"],
        width,
        label="Vertical PGV"
    )

    ax.bar(
        x + width / 2,
        result_df["Transverse_PGV_mm_s"],
        width,
        label="Transverse PGV"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(result_df["Station"])
    ax.set_xlabel("Station")
    ax.set_ylabel("Peak ground velocity (mm/s)")
    ax.set_title("2010 Maule: Station PGV Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "30_maule_pgv_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    median_pgv = (
        result_df["Transverse_PGV_mm_s"].median()
    )

    median_stress = (
        result_df["Stress_Proxy_kPa"].median()
    )

    print("\nMedian transverse PGV:",
          round(median_pgv, 5), "mm/s")

    print("Median stress proxy:",
          round(median_stress, 3), "kPa")

else:
    print("\nNo eligible stations processed.")
    print("Review the station failure report.")

if failures:

    failure_df = pd.DataFrame(failures)

    failure_df.to_csv(
        RESULTS / "12_maule_station_failures.csv",
        index=False
    )

    print("\nSTATION FAILURES")
    print(failure_df.to_string(index=False))

print("\n======================================")
print("SCRIPT 12 COMPLETED")
print("======================================")
