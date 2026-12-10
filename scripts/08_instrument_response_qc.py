#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 02:53:15 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

from obspy import UTCDateTime, read, read_inventory
from obspy.clients.fdsn import Client

# =====================================================
# 1. PROJECT FOLDERS
# =====================================================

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

stations = ["PVMO", "PBMO", "UTMT", "SIUC", "MPH"]
channels = ["BHZ", "BHN", "BHE"]

# =====================================================
# 2. ANALYSIS SETTINGS
# =====================================================

origin = UTCDateTime("2011-03-11T05:46:24")

event_start = UTCDateTime("2011-03-11T06:20:00")
event_end = UTCDateTime("2011-03-11T07:15:00")

# Pre-event baseline used for noise comparison
noise_start = UTCDateTime("2011-03-11T04:46:24")
noise_end = UTCDateTime("2011-03-11T05:36:24")

# Download extra data before and after the noise
# interval to reduce preprocessing edge effects.
noise_download_start = noise_start - 600
noise_download_end = noise_end + 600

freq_min = 0.02
freq_max = 0.10

# Instrument response evaluation frequencies
frequencies = np.logspace(-3, 0, 250)

# Specific frequencies for numerical output
check_freqs = [0.00833, 0.02, 0.03333, 0.05, 0.10]

metadata_results = []
amplitude_results = []
response_results = []

# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================

def rms(data):
    data = np.asarray(data, dtype=float)
    return float(np.sqrt(np.mean(data ** 2)))


def align_trace(trace, start, end):
    """
    Interpolate one trace onto an exact time grid.
    Does not extrapolate missing waveform data.
    """

    fs = trace.stats.sampling_rate
    npts = int(round((end - start) * fs)) + 1

    target = np.arange(npts) / fs

    original = (
        trace.stats.starttime - start
        + np.arange(trace.stats.npts) / fs
    )

    if target[0] < original[0] - 1e-6:
        raise ValueError("Missing samples at window start")

    if target[-1] > original[-1] + 1e-6:
        raise ValueError("Missing samples at window end")

    return np.interp(target, original, trace.data)


def corrected_band_data(trace, inventory, start, end):
    """
    Remove instrument response and apply
    0.02-0.10 Hz bandpass before extracting
    the requested window.
    """

    tr = trace.copy()

    tr.detrend("demean")
    tr.detrend("linear")
    tr.taper(max_percentage=0.05)

    tr.remove_response(
        inventory=inventory,
        output="VEL",
        pre_filt=(0.003, 0.005, 1.0, 2.0),
        water_level=60
    )

    tr.filter(
        "bandpass",
        freqmin=freq_min,
        freqmax=freq_max,
        corners=4,
        zerophase=True
    )

    return align_trace(tr, start, end)


def sensor_description(channel):
    """
    Extract available equipment information.
    Generic metadata will remain generic.
    """

    sensor = getattr(channel, "sensor", None)

    if sensor is None:
        return "Not specified"

    parts = [
        getattr(sensor, "manufacturer", None),
        getattr(sensor, "model", None),
        getattr(sensor, "description", None)
    ]

    parts = [str(p).strip() for p in parts if p]

    # Remove duplicate descriptions
    parts = list(dict.fromkeys(parts))

    return " | ".join(parts) if parts else "Not specified"


# =====================================================
# 4. PROCESS THE FIVE STATIONS
# =====================================================

for station in stations:

    print("\n====================================")
    print("STATION:", station)
    print("====================================")

    raw_file = DATA / f"{station}_raw.mseed"
    xml_file = DATA / f"{station}_response.xml"

    if not raw_file.exists() or not xml_file.exists():
        print("Missing saved event data or StationXML.")
        continue

    try:
        st = read(str(raw_file))
        inv = read_inventory(str(xml_file))

        # Use location code from the saved BHZ trace
        vertical_traces = st.select(channel="BHZ")

        if len(vertical_traces) != 1:
            raise ValueError(
                "Expected one BHZ trace in saved data."
            )

        location = vertical_traces[0].stats.location

        print("Location code:", repr(location))

        # -----------------------------------------
        # 4.1 HISTORICAL INSTRUMENT METADATA
        # -----------------------------------------

        station_inv = inv.select(
            network="NM",
            station=station,
            location=location,
            time=origin
        )

        if not len(station_inv):
            raise ValueError("No matching 2011 metadata.")

        station_info = station_inv[0][0]

        selected_channels = {}

        for ch in station_info.channels:
            if (
                ch.code in channels
                and ch.location_code == location
            ):
                selected_channels[ch.code] = ch

        for channel_name in channels:

            if channel_name not in selected_channels:
                print("Missing metadata:", channel_name)
                continue

            ch = selected_channels[channel_name]

            response = inv.get_response(
                f"NM.{station}.{location}.{channel_name}",
                origin
            )

            sensitivity = response.instrument_sensitivity

            sensor = sensor_description(ch)

            print("\nChannel:", channel_name)
            print("Sensor information:", sensor)
            print("Azimuth:", ch.azimuth)
            print("Dip:", ch.dip)
            print(
                "Reported sensitivity:",
                sensitivity.value
            )
            print(
                "Sensitivity frequency:",
                sensitivity.frequency, "Hz"
            )

            metadata_results.append({
                "Station": station,
                "Location": location,
                "Channel": channel_name,
                "Sensor": sensor,
                "Channel_Start": str(ch.start_date),
                "Channel_End": str(ch.end_date),
                "Sensitivity": sensitivity.value,
                "Sensitivity_Frequency_Hz":
                    sensitivity.frequency,
                "Azimuth": ch.azimuth,
                "Dip": ch.dip
            })

            # -------------------------------------
            # 4.2 FREQUENCY RESPONSE
            # -------------------------------------

            try:
                frequency_response = (
                    response.get_evalresp_response_for_frequencies(
                        frequencies,
                        output="VEL"
                    )
                )

                response_amplitude = np.abs(
                    frequency_response
                )

                for f, amp in zip(
                    frequencies, response_amplitude
                ):
                    response_results.append({
                        "Station": station,
                        "Channel": channel_name,
                        "Frequency_Hz": f,
                        "Response_Counts_Per_m_s": amp
                    })

                selected_response = (
                    response.get_evalresp_response_for_frequencies(
                        check_freqs,
                        output="VEL"
                    )
                )

                for f, value in zip(
                    check_freqs, selected_response
                ):
                    print(
                        f"Response at {f:.5f} Hz:",
                        f"{abs(value):.6e}"
                    )

            except Exception as error:
                print("Response evaluation failed:", error)

        # -----------------------------------------
        # 4.3 DOWNLOAD OR LOAD PRE-EVENT NOISE
        # -----------------------------------------

        noise_file = DATA / f"{station}_noise_raw.mseed"

        noise_stream = None

        try:
            if noise_file.exists():
                noise_stream = read(str(noise_file))
                print("\nLoaded saved pre-event noise.")
            else:
                noise_stream = client.get_waveforms(
                    network="NM",
                    station=station,
                    location=location if location else "--",
                    channel="BH?",
                    starttime=noise_download_start,
                    endtime=noise_download_end
                )

                noise_stream.write(
                    str(noise_file),
                    format="MSEED"
                )

                print("\nDownloaded pre-event noise.")

        except Exception as error:
            print("Pre-event noise unavailable:", error)

        # -----------------------------------------
        # 4.4 RAW AND CORRECTED AMPLITUDES
        # -----------------------------------------

        for channel_name in channels:

            event_matches = st.select(
                location=location,
                channel=channel_name
            )

            if len(event_matches) != 1:
                continue

            raw_event = event_matches[0]

            # Raw earthquake-window amplitude in counts
            event_counts = align_trace(
                raw_event, event_start, event_end
            )

            raw_rms_counts = rms(event_counts)

            try:
                corrected_event = corrected_band_data(
                    raw_event,
                    inv,
                    event_start,
                    event_end
                )

                event_rms = rms(corrected_event)
                event_peak = np.max(
                    np.abs(corrected_event)
                )

            except Exception as error:
                print(
                    channel_name,
                    "event correction failed:",
                    error
                )
                continue

            noise_rms = np.nan
            noise_ratio = np.nan

            if noise_stream is not None:

                noise_matches = noise_stream.select(
                    location=location,
                    channel=channel_name
                )

                if len(noise_matches) == 1:

                    try:
                        corrected_noise = corrected_band_data(
                            noise_matches[0],
                            inv,
                            noise_start,
                            noise_end
                        )

                        noise_rms = rms(corrected_noise)

                        if noise_rms > 0:
                            noise_ratio = (
                                event_rms / noise_rms
                            )

                    except Exception as error:
                        print(
                            channel_name,
                            "noise correction failed:",
                            error
                        )

            amplitude_results.append({
                "Station": station,
                "Channel": channel_name,
                "Raw_Event_RMS_Counts": raw_rms_counts,
                "Event_RMS_mm_s": event_rms * 1000,
                "Event_PGV_mm_s": event_peak * 1000,
                "Noise_RMS_mm_s": noise_rms * 1000,
                "Event_to_Noise_RMS_Ratio": noise_ratio
            })

            print("\n", channel_name)
            print(
                "Raw event RMS (counts):",
                f"{raw_rms_counts:.6e}"
            )
            print(
                "Corrected event RMS (mm/s):",
                f"{event_rms * 1000:.6e}"
            )
            print(
                "Corrected noise RMS (mm/s):",
                f"{noise_rms * 1000:.6e}"
            )
            print(
                "Event/noise RMS ratio:",
                f"{noise_ratio:.3f}"
            )

    except Exception as error:
        print("QC FAILED:", station, error)


# =====================================================
# 5. SAVE NUMERICAL RESULTS
# =====================================================

metadata_df = pd.DataFrame(metadata_results)
amplitude_df = pd.DataFrame(amplitude_results)
response_df = pd.DataFrame(response_results)

metadata_df.to_csv(
    RESULTS / "08_instrument_metadata.csv",
    index=False
)

amplitude_df.to_csv(
    RESULTS / "08_waveform_amplitude_qc.csv",
    index=False
)

response_df.to_csv(
    RESULTS / "08_response_curves.csv",
    index=False
)

# =====================================================
# 6. FIGURE 18: INSTRUMENT RESPONSE CURVES
# =====================================================

if not response_df.empty:

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True
    )

    for station in stations:

        for channel_name, ax in zip(
            ["BHZ", "BHN"], axes
        ):

            subset = response_df[
                (response_df["Station"] == station)
                & (response_df["Channel"] == channel_name)
            ]

            if subset.empty:
                continue

            ax.loglog(
                subset["Frequency_Hz"],
                subset["Response_Counts_Per_m_s"],
                label=station
            )

    for ax, channel_name in zip(
        axes, ["BHZ", "BHN"]
    ):

        ax.axvspan(
            0.02, 0.10,
            alpha=0.12,
            color="gray"
        )

        ax.set_ylabel(
            f"{channel_name} response\n"
            "Counts / (m/s)"
        )

        ax.grid(which="both", alpha=0.2)
        ax.legend()

    axes[-1].set_xlabel("Frequency (Hz)")

    fig.suptitle(
        "2011 Tohoku: Historical Instrument Responses"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "18_instrument_response_qc.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# =====================================================
# 7. FIGURE 19: CORRECTED EVENT AMPLITUDE
# =====================================================

if not amplitude_df.empty:

    vertical_df = amplitude_df[
        amplitude_df["Channel"] == "BHZ"
    ].set_index("Station")

    fig, ax = plt.subplots(figsize=(9, 5))

    names = [
        s for s in stations
        if s in vertical_df.index
    ]

    values = [
        vertical_df.loc[s, "Event_RMS_mm_s"]
        for s in names
    ]

    ax.bar(names, values)

    ax.set_yscale("log")
    ax.set_xlabel("Station")
    ax.set_ylabel("BHZ event RMS (mm/s)")
    ax.set_title(
        "Response-Corrected Vertical Velocity QC"
    )

    ax.grid(axis="y", which="both", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "19_corrected_amplitude_qc.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# =====================================================
# 8. FIGURE 20: EVENT / NOISE RMS RATIOS
# =====================================================

if not amplitude_df.empty:

    noise_check = amplitude_df[
        amplitude_df["Channel"] == "BHZ"
    ].dropna(
        subset=["Event_to_Noise_RMS_Ratio"]
    )

    if not noise_check.empty:

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.bar(
            noise_check["Station"],
            noise_check["Event_to_Noise_RMS_Ratio"]
        )

        ax.set_xlabel("Station")
        ax.set_ylabel("Event RMS / noise RMS")
        ax.set_title(
            "BHZ Event-to-Noise Amplitude Comparison"
        )

        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            FIGURES / "20_event_noise_amplitude_qc.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()


# =====================================================
# 9. FINAL SUMMARY
# =====================================================

print("\n====================================")
print("SCRIPT 08 COMPLETED")
print("====================================")

print("\nAmplitude QC results:")

if not amplitude_df.empty:
    print(amplitude_df.to_string(index=False))

print("\nFigures saved in:", FIGURES)
print("Results saved in:", RESULTS)

print("\nIMPORTANT:")
print("Response curves alone do not prove")
print("that instrument correction is accurate.")
print("An anomalous station needs separate")
print("metadata and waveform investigation.")
print("Do not use MPH in the stress median")
print("until its measurements are validated.")
