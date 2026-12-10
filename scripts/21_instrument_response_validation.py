#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 10:30:56 2026

@author: asakib
"""


from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from obspy import UTCDateTime, read, read_inventory
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from obspy.signal.rotate import rotate_ne_rt

# ======================================================
# SCRIPT 21: HISTORICAL INSTRUMENT RESPONSE VALIDATION
# ======================================================

PROJECT = Path(
    "/Users/asakib/Documents/First Semester/"
    "Global Seismology/Project"
)

DATA = PROJECT / "data"
FIGURES = PROJECT / "figures"
RESULTS = PROJECT / "results"

FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

client = Client("EARTHSCOPE")

STATIONS = {
    "PVMO": "",
    "PBMO": "",
    "UTMT": "01",
    "SIUC": ""
}

EVENTS = {
    "Maule 2010": {
        "origin": "2010-02-27T06:34:11",
        "lat": -36.122,
        "lon": -72.898,
        "end": "2010-02-27T08:34:11",
        "folder": "maule_waveforms",
        "locations": {}
    },
    "Tohoku 2011": {
        "origin": "2011-03-11T05:46:24",
        "lat": 38.297,
        "lon": 142.373,
        "end": "2011-03-11T08:46:24",
        "folder": "tohoku_waveforms",
        "locations": {}
    },
    "Indian Ocean 2012": {
        "origin": "2012-04-11T08:38:36",
        "lat": 2.327,
        "lon": 93.063,
        # Stop BEFORE the Mw 8.2 event.
        "end": "2012-04-11T10:40:00",
        "folder": "sumatra_2012_waveforms",
        "locations": {"SIUC": "00"}
    }
}

# Frequency bands for sensitivity testing
BANDS = [
    (0.02, 0.10),
    (0.03, 0.10),
    (0.04, 0.10)
]

# Keep the standardized 55-minute interval
# used in Script 17.
START_OFFSET_MIN = -15
END_OFFSET_MIN = 40

PRE_FILTER = (0.003, 0.005, 1.0, 2.0)
WATER_LEVEL = 60

freqs = np.geomspace(0.003, 0.5, 300)

metadata_rows = []
pgv_rows = []
failed_rows = []
response_curves = {}

# ======================================================
# HELPERS
# ======================================================

def load_data(station, location, info):
    """
    Prefer saved full waveforms and historical XML.
    Download only when files are missing or unsuitable.
    """

    origin = UTCDateTime(info["origin"])
    end = UTCDateTime(info["end"])

    folder = DATA / info["folder"]
    folder.mkdir(parents=True, exist_ok=True)

    tag = station if not location else f"{station}_{location}"

    raw_path = folder / f"{tag}_raw.mseed"
    xml_path = folder / f"{tag}_response.xml"

    if raw_path.exists():
        st = read(str(raw_path))
        print("Loaded waveform locally.")
    else:
        print("Downloading missing waveform...")

        st = client.get_waveforms(
            "NM", station,
            location if location else "--",
            "BH?", origin, end
        )

        st.write(str(raw_path), format="MSEED")

    if xml_path.exists():
        inv = read_inventory(str(xml_path))
        print("Loaded StationXML locally.")
    else:
        print("Downloading historical StationXML...")

        inv = client.get_stations(
            network="NM",
            station=station,
            location=location if location else "--",
            channel="BH?",
            starttime=origin,
            endtime=origin + 1,
            level="response"
        )

        inv.write(str(xml_path), format="STATIONXML")

    # Keep only this station/location and required channels.
    st = st.select(
        network="NM",
        station=station,
        location=location
    )

    # Do not include the later 2012 Mw 8.2 event
    # in filtering or response removal.
    if info["folder"] == "sumatra_2012_waveforms":
        st.trim(endtime=end, pad=False)

    required = ["BHZ", "BHN", "BHE"]

    for channel in required:
        selected = st.select(channel=channel)

        if len(selected) != 1:
            raise ValueError(
                f"{channel}: found {len(selected)} traces; "
                "one continuous trace is required."
            )

    if st.get_gaps():
        raise ValueError("Waveform gaps or overlaps detected.")

    return st, inv


def get_channel(inv, station, location, code, origin):
    selected = inv.select(
        network="NM",
        station=station,
        location=location,
        channel=code,
        time=origin
    )

    matches = [
        ch for net in selected
        for sta in net
        for ch in sta.channels
        if ch.code == code
        and ch.location_code == location
    ]

    if len(matches) != 1:
        raise ValueError(
            f"{code}: historical metadata is ambiguous "
            f"({len(matches)} matching channels)"
        )

    return matches[0]


def response_ratio(channel):
    resp = channel.response
    sens = resp.instrument_sensitivity

    if sens is None:
        raise ValueError("Instrument sensitivity missing.")

    if str(sens.input_units).upper() != "M/S":
        raise ValueError(
            "Expected velocity response input units."
        )

    measured = abs(
        resp.get_evalresp_response_for_frequencies(
            [sens.frequency],
            output="VEL"
        )[0]
    )

    if sens.value <= 0:
        raise ValueError("Invalid reported sensitivity.")

    ratio = measured / sens.value

    if not np.isfinite(ratio):
        raise ValueError("Nonfinite response ratio.")

    return float(ratio)


def align(trace, start, end, fs):
    npts = int(round((end - start) * fs)) + 1

    target = np.arange(npts) / fs

    source = (
        float(trace.stats.starttime - start)
        + np.arange(trace.stats.npts)
        / trace.stats.sampling_rate
    )

    if (
        target[0] < source[0] - 1e-6
        or target[-1] > source[-1] + 1e-6
    ):
        raise ValueError("Insufficient waveform coverage.")

    return np.interp(target, source, trace.data)


def angle_difference(a, b):
    return abs((a - b + 180) % 360 - 180)


# ======================================================
# MAIN PROCESSING
# ======================================================

for event_name, info in EVENTS.items():

    print("\n" + "=" * 55)
    print("EVENT:", event_name)
    print("=" * 55)

    origin = UTCDateTime(info["origin"])

    response_curves[event_name] = {}

    for station, default_loc in STATIONS.items():

        location = info["locations"].get(
            station, default_loc
        )

        print("\nStation:", station, "Location:", repr(location))

        try:
            st, inv = load_data(
                station, location, info
            )

            channels = {
                code: get_channel(
                    inv, station, location, code, origin
                )
                for code in ["BHZ", "BHN", "BHE"]
            }

            # Verify orientations before N/E rotation
            zch = channels["BHZ"]
            nch = channels["BHN"]
            ech = channels["BHE"]

            if not (
                abs(zch.dip + 90) <= 5
                and abs(nch.dip) <= 5
                and abs(ech.dip) <= 5
                and angle_difference(nch.azimuth, 0) <= 5
                and angle_difference(ech.azimuth, 90) <= 5
            ):
                raise ValueError(
                    "Nonstandard channel orientation."
                )

            ratios = {
                code: response_ratio(channels[code])
                for code in channels
            }

            if any(
                not 0.8 <= value <= 1.2
                for value in ratios.values()
            ):
                raise ValueError(
                    "Historical sensitivity mismatch."
                )

            sensor = (
                zch.sensor.description
                if zch.sensor is not None
                else "Unknown"
            )

            sensor = sensor or "Not specified"

            print("Historical sensor:", sensor)
            print("BHZ response ratio:", ratios["BHZ"])

            metadata_rows.append({
                "Event": event_name,
                "Station": station,
                "Location": location,
                "Sensor_Description": sensor,
                "Epoch_Start": str(zch.start_date),
                "Epoch_End": str(zch.end_date),
                "Sensitivity_Ratio_BHZ": ratios["BHZ"],
                "Sensitivity_Ratio_BHN": ratios["BHN"],
                "Sensitivity_Ratio_BHE": ratios["BHE"]
            })

            # Store BHZ frequency response for plotting
            response = np.abs(
                zch.response
                .get_evalresp_response_for_frequencies(
                    freqs, output="VEL"
                )
            )

            response_curves[event_name][station] = response

            # --------------------------------------
            # Common arrival-centered time interval
            # --------------------------------------

            distance_m, az, _ = gps2dist_azimuth(
                zch.latitude,
                zch.longitude,
                info["lat"],
                info["lon"]
            )

            distance_km = distance_m / 1000

            arrival = origin + distance_km / 3.5

            start = arrival + START_OFFSET_MIN * 60
            end = arrival + END_OFFSET_MIN * 60

            if end >= UTCDateTime(info["end"]):
                raise ValueError(
                    "Analysis window reaches recording cutoff."
                )

            # --------------------------------------
            # Response removal once per station
            # --------------------------------------

            vel = st.copy()

            vel.detrend("demean")
            vel.detrend("linear")
            vel.taper(max_percentage=0.05)

            vel.remove_response(
                inventory=inv,
                output="VEL",
                pre_filt=PRE_FILTER,
                water_level=WATER_LEVEL
            )

            baseline_pgv = None

            for low, high in BANDS:

                filtered = vel.copy()

                filtered.filter(
                    "bandpass",
                    freqmin=low,
                    freqmax=high,
                    corners=4,
                    zerophase=True
                )

                fs = filtered.select(
                    channel="BHZ"
                )[0].stats.sampling_rate

                north = align(
                    filtered.select(channel="BHN")[0],
                    start, end, fs
                )

                east = align(
                    filtered.select(channel="BHE")[0],
                    start, end, fs
                )

                radial, transverse = rotate_ne_rt(
                    north, east, az
                )

                pgv = (
                    np.max(np.abs(transverse)) * 1000
                )

                if baseline_pgv is None:
                    baseline_pgv = pgv

                change = (
                    100 * (pgv / baseline_pgv - 1)
                    if baseline_pgv > 0 else np.nan
                )

                pgv_rows.append({
                    "Event": event_name,
                    "Station": station,
                    "Band_Low_Hz": low,
                    "Band_High_Hz": high,
                    "Transverse_PGV_mm_s": pgv,
                    "Change_From_Baseline_Percent": change
                })

                print(
                    f"Band {low:.2f}-{high:.2f} Hz: "
                    f"PGV = {pgv:.5f} mm/s, "
                    f"change = {change:.2f}%"
                )

        except Exception as exc:

            print("FAILED:", exc)

            failed_rows.append({
                "Event": event_name,
                "Station": station,
                "Reason": str(exc)
            })


# ======================================================
# SAVE DATA
# ======================================================

metadata_df = pd.DataFrame(metadata_rows)
pgv_df = pd.DataFrame(pgv_rows)
failure_df = pd.DataFrame(failed_rows)

metadata_df.to_csv(
    RESULTS / "21_historical_instrument_metadata.csv",
    index=False
)

pgv_df.to_csv(
    RESULTS / "21_filter_sensitivity.csv",
    index=False
)

failure_df.to_csv(
    RESULTS / "21_instrument_validation_failures.csv",
    index=False
)

# ======================================================
# FIGURE 55: HISTORICAL BHZ RESPONSES
# ======================================================

fig, axes = plt.subplots(
    1, 3, figsize=(15, 4.5), sharey=True
)

for ax, (event, curves) in zip(
    axes, response_curves.items()
):

    for station, response in curves.items():

        ax.loglog(
            freqs, response,
            label=station,
            linewidth=1.5
        )

    ax.axvspan(
        0.02, 0.10,
        color="gray",
        alpha=0.15
    )

    ax.set_title(event)
    ax.set_xlabel("Frequency (Hz)")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend()

axes[0].set_ylabel(
    "BHZ response magnitude [counts / (m/s)]"
)

fig.suptitle(
    "Historical Instrument Responses During Three Events"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "55_historical_response_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ======================================================
# FIGURE 56: FILTER-SENSITIVITY COMPARISON
# ======================================================

if not pgv_df.empty:

    baseline = pgv_df[
        np.isclose(pgv_df["Band_Low_Hz"], 0.02)
    ]

    pgv_median = (
        pgv_df.groupby(
            ["Event", "Band_Low_Hz"]
        )["Transverse_PGV_mm_s"]
        .median()
        .reset_index()
    )

    pgv_median.to_csv(
        RESULTS / "21_event_median_filter_sensitivity.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    for event in EVENTS:

        subset = pgv_median[
            pgv_median["Event"] == event
        ].sort_values("Band_Low_Hz")

        ax.plot(
            subset["Band_Low_Hz"],
            subset["Transverse_PGV_mm_s"],
            "o-",
            label=event
        )

    ax.set_xlabel("Lower cutoff frequency (Hz)")
    ax.set_ylabel("Median transverse PGV (mm/s)")
    ax.set_title(
        "PGV Sensitivity to Bandpass Frequency"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / "56_filter_sensitivity_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # ------------------------------------------
    # FIGURE 57: PERCENT CHANGE BY STATION
    # ------------------------------------------

    selected = pgv_df[
        np.isclose(pgv_df["Band_Low_Hz"], 0.04)
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    for event in EVENTS:

        subset = (
            selected[selected["Event"] == event]
            .set_index("Station")
            .reindex(list(STATIONS.keys()))
        )

        ax.plot(
            list(STATIONS.keys()),
            subset["Change_From_Baseline_Percent"],
            "o-",
            label=event
        )

    ax.axhline(
        0, linestyle="--",
        color="black", linewidth=0.8
    )

    ax.set_xlabel("Seismic station")
    ax.set_ylabel("PGV change (%)")
    ax.set_title(
        "0.04-0.10 Hz vs 0.02-0.10 Hz"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / "57_station_filter_sensitivity.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

print("\n" + "=" * 55)
print("SCRIPT 21 COMPLETED")
print("=" * 55)

print("\nHISTORICAL INSTRUMENTS")
print(metadata_df.to_string(index=False))

if not pgv_df.empty:
    print("\nFILTERED PGV MEDIANS")
    print(pgv_median.to_string(index=False))

print("\nPROCESSING FAILURES:", len(failure_df))

if not failure_df.empty:
    print(failure_df.to_string(index=False))

print("\nFigures saved in:", FIGURES)
print("Results saved in:", RESULTS)

print("\nScientific cautions:")
print("- Sensor descriptions depend on StationXML.")
print("- Sensitivity ratios do not independently")
print("  validate complete instrument calibration.")
print("- Different filters measure different")
print("  portions of the ground-motion signal.")
print("- PGV is not resolved fault shear stress.")
