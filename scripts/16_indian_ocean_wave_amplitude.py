#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 03:45:11 2026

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

DATA = PROJECT / "data" / "sumatra_2012_waveforms"
FIGURES = PROJECT / "figures"
RESULTS = PROJECT / "results"

for folder in [DATA, FIGURES, RESULTS]:
    folder.mkdir(parents=True, exist_ok=True)

client = Client("EARTHSCOPE")

# =====================================================
# 2. EVENT INFORMATION
# =====================================================

# April 11, 2012 Mw 8.6 Indian Ocean earthquake
origin = UTCDateTime("2012-04-11T08:38:36")

event_lat = 2.327
event_lon = 93.063

# Later Mw 8.2 earthquake
second_origin = UTCDateTime("2012-04-11T10:43:09")

# Download a longer interval for preprocessing
download_start = origin
download_end = UTCDateTime("2012-04-11T11:10:00")

# Mainshock-only candidate measurement interval
window_start = UTCDateTime("2012-04-11T09:30:00")
window_end = UTCDateTime("2012-04-11T10:35:00")

# Frequency band: same as previous events
freq_min = 0.02
freq_max = 0.10

# Assumed elastic parameters
shear_modulus = 30e9       # Pa
wave_velocity = 3500.0     # m/s

# Use exact historical location codes from Script 14
stations = [
    ("PVMO", ""),
    ("PBMO", ""),
    ("UTMT", "01"),
    ("SIUC", "00")
]

results = []
failures = []

# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================

def align_component(trace, start, end, fs):
    """
    Align a waveform to an exact shared time grid.
    Reject missing data rather than extrapolating.
    """

    npts = int(round((end - start) * fs)) + 1

    target_times = np.arange(npts) / fs

    original_times = (
        float(trace.stats.starttime - start)
        + np.arange(trace.stats.npts)
        / trace.stats.sampling_rate
    )

    if (
        target_times[0] < original_times[0] - 1e-6
        or target_times[-1] > original_times[-1] + 1e-6
    ):
        raise ValueError(
            "Insufficient coverage for common time grid"
        )

    return np.interp(
        target_times,
        original_times,
        trace.data
    )


def angle_error(a, b):
    return abs((a - b + 180) % 360 - 180)


def historical_channel(inv, sta, loc, code):
    """
    Find the response metadata active at event origin.
    """

    selected = inv.select(
        network="NM",
        station=sta,
        location=loc,
        channel=code,
        time=origin
    )

    matching = [
        ch
        for net in selected
        for station in net
        for ch in station.channels
        if ch.code == code
        and ch.location_code == loc
        and (
            ch.start_date is None
            or ch.start_date <= origin
        )
        and (
            ch.end_date is None
            or origin < ch.end_date
        )
    ]

    if len(matching) != 1:
        raise ValueError(
            f"{code}: expected one historical channel, "
            f"found {len(matching)}"
        )

    return matching[0]


def response_check(channel):
    """
    Compare evaluated velocity response at the
    reference frequency with reported sensitivity.
    """

    response = channel.response
    sensitivity = response.instrument_sensitivity

    if sensitivity is None:
        raise ValueError("Missing instrument sensitivity")

    f = sensitivity.frequency
    reported = sensitivity.value

    if not f or not reported or reported <= 0:
        raise ValueError("Invalid sensitivity")

    if sensitivity.input_units not in ("M/S", "m/s"):
        raise ValueError(
            "Unexpected response input units: "
            + str(sensitivity.input_units)
        )

    evaluated = abs(
        response.get_evalresp_response_for_frequencies(
            [f],
            output="VEL"
        )[0]
    )

    ratio = evaluated / reported

    if (
        not np.isfinite(ratio)
        or not 0.8 <= ratio <= 1.2
    ):
        raise ValueError(
            f"Instrument response mismatch: {ratio:.5g}"
        )

    return float(ratio)


def peak(data):
    return float(np.max(np.abs(data)))


# =====================================================
# 4. PROCESS EACH STATION
# =====================================================

for sta, loc in stations:

    print("\n========================================")
    print("PROCESSING STATION:", sta)
    print("LOCATION:", repr(loc))
    print("========================================")

    tag = f"{sta}_{loc}" if loc else sta

    try:

        # -----------------------------------------
        # 4.1 LOAD OR DOWNLOAD FULL WAVEFORMS
        # -----------------------------------------

        raw_file = DATA / f"{tag}_raw.mseed"
        xml_file = DATA / f"{tag}_response.xml"

        # Use fresh full waveforms. Short samples
        # from Script 14 are not sufficient.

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

        print("\nDownloaded waveforms:")
        print(st)

        # -----------------------------------------
        # 4.2 CHECK WAVEFORM COMPONENTS
        # -----------------------------------------

        required = ["BHZ", "BHN", "BHE"]

        traces = {}

        for code in required:

            matching = st.select(
                station=sta,
                location=loc,
                channel=code
            )

            if len(matching) != 1:
                raise ValueError(
                    f"{code}: expected one trace, "
                    f"found {len(matching)}"
                )

            traces[code] = matching[0]

        if st.get_gaps():
            raise ValueError(
                "Waveform gaps or overlaps detected"
            )

        fs = traces["BHZ"].stats.sampling_rate

        if any(
            not np.isclose(tr.stats.sampling_rate, fs)
            for tr in traces.values()
        ):
            raise ValueError(
                "Sampling rates are not identical"
            )

        print("Sampling frequency:", fs, "Hz")

        # -----------------------------------------
        # 4.3 CHECK HISTORICAL INSTRUMENT RESPONSES
        # -----------------------------------------

        metadata = {
            code: historical_channel(
                inv, sta, loc, code
            )
            for code in required
        }

        z_ch = metadata["BHZ"]
        n_ch = metadata["BHN"]
        e_ch = metadata["BHE"]

        orientation_ok = (
            abs(z_ch.dip + 90) <= 5
            and abs(n_ch.dip) <= 5
            and abs(e_ch.dip) <= 5
            and angle_error(n_ch.azimuth, 0) <= 5
            and angle_error(e_ch.azimuth, 90) <= 5
        )

        if not orientation_ok:
            raise ValueError(
                "Nonstandard channel orientation"
            )

        ratios = {
            code: response_check(metadata[code])
            for code in required
        }

        print("Response ratios:", ratios)

        # Save only after metadata and data checks
        st.write(
            str(raw_file),
            format="MSEED"
        )

        inv.write(
            str(xml_file),
            format="STATIONXML"
        )

        # -----------------------------------------
        # 4.4 INSTRUMENT RESPONSE REMOVAL
        # -----------------------------------------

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

        # -----------------------------------------
        # 4.5 BANDPASS FILTER
        # -----------------------------------------

        velocity.filter(
            "bandpass",
            freqmin=freq_min,
            freqmax=freq_max,
            corners=4,
            zerophase=True
        )

        # -----------------------------------------
        # 4.6 ALIGN COMPONENTS
        # -----------------------------------------

        z = align_component(
            velocity.select(
                station=sta,
                location=loc,
                channel="BHZ"
            )[0],
            window_start, window_end, fs
        )

        n = align_component(
            velocity.select(
                station=sta,
                location=loc,
                channel="BHN"
            )[0],
            window_start, window_end, fs
        )

        e = align_component(
            velocity.select(
                station=sta,
                location=loc,
                channel="BHE"
            )[0],
            window_start, window_end, fs
        )

        if not (
            np.isfinite(z).all()
            and np.isfinite(n).all()
            and np.isfinite(e).all()
        ):
            raise ValueError(
                "Nonfinite corrected waveform samples"
            )

        print("Aligned samples:", len(z))

        # -----------------------------------------
        # 4.7 DISTANCE AND COMPONENT ROTATION
        # -----------------------------------------

        station_lat = z_ch.latitude
        station_lon = z_ch.longitude

        distance_m, azimuth, _ = gps2dist_azimuth(
            station_lat,
            station_lon,
            event_lat,
            event_lon
        )

        distance_km = distance_m / 1000

        radial, transverse = rotate_ne_rt(
            n, e, azimuth
        )

        # -----------------------------------------
        # 4.8 SURFACE-WAVE ARRIVAL ESTIMATES
        # -----------------------------------------

        fast_arrival = origin + distance_km / 4.5
        reference_arrival = origin + distance_km / 3.5
        slow_arrival = origin + distance_km / 3.0

        # -----------------------------------------
        # 4.9 CALCULATE PEAK GROUND VELOCITY
        # -----------------------------------------

        pgv_z = peak(z)
        pgv_r = peak(radial)
        pgv_t = peak(transverse)

        # Three-component vector magnitude,
        # maximum at the same sample.
        vector_speed = np.sqrt(
            z**2 + radial**2 + transverse**2
        )

        pgv_vector = float(np.max(vector_speed))

        # -----------------------------------------
        # 4.10 APPROXIMATE DYNAMIC STRESS
        # -----------------------------------------

        stress_t = (
            shear_modulus * pgv_t / wave_velocity
        )

        stress_vector = (
            shear_modulus * pgv_vector / wave_velocity
        )

        # Peak time of transverse component
        peak_index = np.argmax(np.abs(transverse))
        peak_time = window_start + peak_index / fs

        # -----------------------------------------
        # 4.11 PRINT RESULTS
        # -----------------------------------------

        print("\nRESULTS")
        print("Distance:", round(distance_km, 2), "km")
        print("Fast estimated arrival:", fast_arrival)
        print("Slow estimated arrival:", slow_arrival)

        print(
            f"Vertical PGV: {pgv_z * 1000:.6f} mm/s"
        )
        print(
            f"Radial PGV: {pgv_r * 1000:.6f} mm/s"
        )
        print(
            f"Transverse PGV: {pgv_t * 1000:.6f} mm/s"
        )
        print(
            f"Vector PGV: {pgv_vector * 1000:.6f} mm/s"
        )
        print(
            f"Transverse stress proxy: "
            f"{stress_t / 1000:.4f} kPa"
        )
        print(
            f"Vector stress proxy: "
            f"{stress_vector / 1000:.4f} kPa"
        )

        # -----------------------------------------
        # 4.12 SAVE NUMERICAL RESULTS
        # -----------------------------------------

        results.append({
            "Station": sta,
            "Location": loc,
            "Distance_km": distance_km,
            "Response_Ratio_BHZ": ratios["BHZ"],
            "Response_Ratio_BHN": ratios["BHN"],
            "Response_Ratio_BHE": ratios["BHE"],
            "Fast_Arrival_UTC": str(fast_arrival),
            "Reference_Arrival_UTC":
                str(reference_arrival),
            "Slow_Arrival_UTC": str(slow_arrival),
            "Vertical_PGV_mm_s": pgv_z * 1000,
            "Radial_PGV_mm_s": pgv_r * 1000,
            "Transverse_PGV_mm_s": pgv_t * 1000,
            "Vector_PGV_mm_s": pgv_vector * 1000,
            "Transverse_Peak_UTC": str(peak_time),
            "Transverse_Stress_Proxy_kPa":
                stress_t / 1000,
            "Vector_Stress_Proxy_kPa":
                stress_vector / 1000
        })

        # -----------------------------------------
        # 4.13 PLOT WAVEFORMS
        # -----------------------------------------

        minutes = np.arange(len(z)) / fs / 60

        fast_min = (
            fast_arrival - window_start
        ) / 60

        slow_min = (
            slow_arrival - window_start
        ) / 60

        fig, axes = plt.subplots(
            3, 1,
            figsize=(11, 8),
            sharex=True
        )

        components = [
            (z, "Vertical velocity (mm/s)"),
            (radial, "Radial velocity (mm/s)"),
            (transverse, "Transverse velocity (mm/s)")
        ]

        for ax, (wave, ylabel) in zip(
            axes, components
        ):

            ax.plot(
                minutes,
                wave * 1000,
                linewidth=0.75
            )

            ax.axvspan(
                fast_min,
                slow_min,
                color="gray",
                alpha=0.15
            )

            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)

        axes[0].set_title(
            f"{sta}: 2012 Indian Ocean Mainshock"
        )

        axes[-1].set_xlabel(
            "Minutes since 09:30 UTC"
        )

        fig.tight_layout()

        fig.savefig(
            FIGURES / f"40_indian_ocean_{tag}_waveforms.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()

        print("Station figure saved.")

    except Exception as error:

        failures.append({
            "Station": sta,
            "Location": loc,
            "Reason": str(error)
        })

        print("\nSTATION SKIPPED:", sta)
        print("Reason:", error)


# =====================================================
# 5. SAVE RESULTS
# =====================================================

if results:

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS / "16_indian_ocean_pgv_stress.csv",
        index=False
    )

    print("\n========================================")
    print("INDIAN OCEAN STATION COMPARISON")
    print("========================================")

    print(results_df.to_string(index=False))

    # -----------------------------------------
    # FIGURE 41: PGV COMPARISON
    # -----------------------------------------

    x = np.arange(len(results_df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - width / 2,
        results_df["Vertical_PGV_mm_s"],
        width,
        label="Vertical PGV"
    )

    ax.bar(
        x + width / 2,
        results_df["Transverse_PGV_mm_s"],
        width,
        label="Transverse PGV"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Station"])

    ax.set_xlabel("Seismic station")
    ax.set_ylabel("Peak ground velocity (mm/s)")

    ax.set_title(
        "2012 Indian Ocean Mainshock: PGV Comparison"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "41_indian_ocean_pgv_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # -----------------------------------------
    # FIGURE 42: DYNAMIC STRESS
    # -----------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    values = results_df[
        "Transverse_Stress_Proxy_kPa"
    ]

    ax.bar(
        results_df["Station"],
        values
    )

    ax.set_xlabel("Seismic station")
    ax.set_ylabel("Dynamic-stress proxy (kPa)")

    ax.set_title(
        "2012 Indian Ocean: Transverse Stress Proxy"
    )

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "42_indian_ocean_dynamic_stress.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # -----------------------------------------
    # MEDIAN VALUES
    # -----------------------------------------

    median_pgv = results_df[
        "Transverse_PGV_mm_s"
    ].median()

    median_stress = results_df[
        "Transverse_Stress_Proxy_kPa"
    ].median()

    print("\n========================================")
    print("FOUR-STATION MEDIAN RESULTS")
    print("========================================")

    print(
        f"Median transverse PGV: "
        f"{median_pgv:.6f} mm/s"
    )

    print(
        f"Median transverse stress proxy: "
        f"{median_stress:.4f} kPa"
    )

else:
    print("\nNo station passed all processing checks.")

# =====================================================
# 6. SAVE FAILURE REPORT
# =====================================================

if failures:

    pd.DataFrame(failures).to_csv(
        RESULTS / "16_indian_ocean_station_failures.csv",
        index=False
    )

    print("\nSTATION FAILURES")

    print(
        pd.DataFrame(failures).to_string(
            index=False
        )
    )

# =====================================================
# 7. COMPLETION
# =====================================================

print("\n========================================")
print("SCRIPT 16 COMPLETED")
print("========================================")

print("Figures saved in:", FIGURES)
print("Results saved in:", RESULTS)

print("\nImportant limitations:")
print("- Mainshock window is provisional.")
print("- Historical sensitivity check is not")
print("  independent instrument validation.")
print("- The later Mw 8.2 event is excluded")
print("  by the mainshock measurement window.")
print("- Stress estimates are approximate proxies.")
