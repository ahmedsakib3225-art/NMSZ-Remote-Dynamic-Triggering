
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

DATA = PROJECT / "data" / "tohoku_waveforms"
FIGURES = PROJECT / "figures"
RESULTS = PROJECT / "results"

for folder in [DATA, FIGURES, RESULTS]:
    folder.mkdir(parents=True, exist_ok=True)

# =====================================================
# 2. EARTHQUAKE INFORMATION
# =====================================================

client = Client("EARTHSCOPE")

# 2011 Tohoku earthquake
origin = UTCDateTime("2011-03-11T05:46:24")

event_lat = 38.297
event_lon = 142.373

# Download three hours of data
start = origin
end = origin + 3 * 3600

# Candidate surface-wave analysis window
window_start = UTCDateTime("2011-03-11T06:25:00")
window_end = UTCDateTime("2011-03-11T07:15:00")

# Stations
stations = ["PVMO", "PBMO"]

# Bandpass frequency range
freq_min = 0.02
freq_max = 0.10

# Approximate elastic parameters
shear_modulus = 30e9       # Pa
phase_velocity = 3500.0    # m/s

# Store results from each station
results = []

# =====================================================
# 3. FUNCTION: ALIGN WAVEFORM COMPONENTS
# =====================================================

def align_component(trace, target_start, target_end, fs):
    """
    Interpolate one waveform onto a common time grid.

    This corrects small sample-timing differences
    between BHE, BHN, and BHZ.
    """

    duration = target_end - target_start

    n_samples = int(round(duration * fs)) + 1

    # Common target times in seconds
    target_times = np.arange(n_samples) / fs

    # Original trace sample times relative
    # to the analysis-window start
    original_times = (
        trace.stats.starttime - target_start
        + np.arange(trace.stats.npts)
        / trace.stats.sampling_rate
    )

    # Verify that all target samples are covered
    if (
        target_times[0] < original_times[0] - 1e-6
        or target_times[-1] > original_times[-1] + 1e-6
    ):
        raise ValueError(
            f"{trace.id}: insufficient time coverage "
            "for the selected analysis window."
        )

    aligned_data = np.interp(
        target_times,
        original_times,
        trace.data
    )

    return aligned_data


# =====================================================
# 4. PROCESS EACH STATION
# =====================================================

for station in stations:

    print("\n====================================")
    print("PROCESSING STATION:", station)
    print("====================================")

    try:

        # -----------------------------------------
        # 4.1 DOWNLOAD THREE-COMPONENT WAVEFORMS
        # -----------------------------------------

        st = client.get_waveforms(
            network="NM",
            station=station,
            location="--",
            channel="BH?",
            starttime=start,
            endtime=end
        )

        print("\nDownloaded waveforms:")
        print(st)

        # -----------------------------------------
        # 4.2 DOWNLOAD HISTORICAL INSTRUMENT RESPONSE
        # -----------------------------------------

        inv = client.get_stations(
            network="NM",
            station=station,
            location="--",
            channel="BH?",
            starttime=origin,
            endtime=end,
            level="response"
        )

        # Save original data
        st.write(
            str(DATA / f"{station}_raw.mseed"),
            format="MSEED"
        )

        inv.write(
            str(DATA / f"{station}_response.xml"),
            format="STATIONXML"
        )

        # -----------------------------------------
        # 4.3 CHECK AVAILABLE COMPONENTS
        # -----------------------------------------

        required = ["BHZ", "BHN", "BHE"]

        for channel in required:

            matches = st.select(channel=channel)

            if len(matches) != 1:
                raise ValueError(
                    f"{channel}: expected one trace, "
                    f"found {len(matches)}"
                )

        # Check for gaps and overlaps
        gaps = st.get_gaps()

        if gaps:
            raise ValueError(
                "Waveform gaps or overlaps detected."
            )

        # Check sampling rates
        sampling_rates = [
            tr.stats.sampling_rate
            for tr in st
        ]

        if not np.allclose(
            sampling_rates,
            sampling_rates[0]
        ):
            raise ValueError(
                "Different sampling rates detected."
            )

        fs = sampling_rates[0]

        print("\nSampling frequency:", fs, "Hz")

        # -----------------------------------------
        # 4.4 REMOVE INSTRUMENT RESPONSE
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

        print("Instrument response removed.")

        # -----------------------------------------
        # 4.5 APPLY BANDPASS FILTER
        # -----------------------------------------

        filtered = velocity.copy()

        filtered.filter(
            "bandpass",
            freqmin=freq_min,
            freqmax=freq_max,
            corners=4,
            zerophase=True
        )

        print(
            f"Bandpass filter: "
            f"{freq_min}-{freq_max} Hz"
        )

        # -----------------------------------------
        # 4.6 SELECT THREE COMPONENTS
        # -----------------------------------------

        z = filtered.select(channel="BHZ")[0]
        n = filtered.select(channel="BHN")[0]
        e = filtered.select(channel="BHE")[0]

        # -----------------------------------------
        # 4.7 CORRECT SAMPLE TIMING DIFFERENCES
        # -----------------------------------------

        vertical = align_component(
            z, window_start, window_end, fs
        )

        north = align_component(
            n, window_start, window_end, fs
        )

        east = align_component(
            e, window_start, window_end, fs
        )

        print("\nComponents aligned successfully.")
        print("Aligned samples:", len(vertical))
        print("Analysis duration:", window_end - window_start,
              "seconds")

        # -----------------------------------------
        # 4.8 STATION COORDINATES
        # -----------------------------------------

        sta_info = inv[0][0]

        station_lat = sta_info.latitude
        station_lon = sta_info.longitude

        # Azimuth from station toward earthquake
        distance_m, azimuth, _ = gps2dist_azimuth(
            station_lat,
            station_lon,
            event_lat,
            event_lon
        )

        # Back-azimuth of arriving wave:
        # station -> earthquake
        baz = azimuth

        # -----------------------------------------
        # 4.9 ROTATE NORTH-EAST INTO RADIAL-TRANSVERSE
        # -----------------------------------------

        radial, transverse = rotate_ne_rt(
            north,
            east,
            baz
        )

        print("Horizontal components rotated.")

        # -----------------------------------------
        # 4.10 CALCULATE PEAK GROUND VELOCITY
        # -----------------------------------------

        pgv_vertical = np.max(
            np.abs(vertical)
        )

        pgv_transverse = np.max(
            np.abs(transverse)
        )

        pgv_radial = np.max(
            np.abs(radial)
        )

        # -----------------------------------------
        # 4.11 ESTIMATE DYNAMIC STRAIN AND STRESS
        # -----------------------------------------

        strain_vertical = (
            pgv_vertical / phase_velocity
        )

        strain_transverse = (
            pgv_transverse / phase_velocity
        )

        stress_vertical = (
            shear_modulus * strain_vertical
        )

        stress_transverse = (
            shear_modulus * strain_transverse
        )

        # -----------------------------------------
        # 4.12 PRINT STATION RESULTS
        # -----------------------------------------

        print("\n---------- RESULTS ----------")

        print(
            f"Distance: {distance_m / 1000:.2f} km"
        )

        print(
            f"Back-azimuth: {baz:.2f} degrees"
        )

        print(
            f"Vertical PGV: "
            f"{pgv_vertical * 1000:.6f} mm/s"
        )

        print(
            f"Radial PGV: "
            f"{pgv_radial * 1000:.6f} mm/s"
        )

        print(
            f"Transverse PGV: "
            f"{pgv_transverse * 1000:.6f} mm/s"
        )

        print(
            f"Vertical stress proxy: "
            f"{stress_vertical / 1000:.4f} kPa"
        )

        print(
            f"Transverse stress proxy: "
            f"{stress_transverse / 1000:.4f} kPa"
        )

        # -----------------------------------------
        # 4.13 STORE NUMERICAL RESULTS
        # -----------------------------------------

        results.append({
            "Station": station,
            "Distance_km": distance_m / 1000,
            "Back_Azimuth_deg": baz,
            "Vertical_PGV_mm_s": pgv_vertical * 1000,
            "Radial_PGV_mm_s": pgv_radial * 1000,
            "Transverse_PGV_mm_s": pgv_transverse * 1000,
            "Vertical_Stress_Proxy_kPa":
                stress_vertical / 1000,
            "Transverse_Stress_Proxy_kPa":
                stress_transverse / 1000
        })

        # -----------------------------------------
        # 4.14 PLOT VERTICAL AND TRANSVERSE VELOCITY
        # -----------------------------------------

        time_minutes = (
            np.arange(len(vertical)) / fs / 60
        )

        fig, axes = plt.subplots(
            2, 1,
            figsize=(11, 6),
            sharex=True
        )

        axes[0].plot(
            time_minutes,
            vertical * 1000,
            linewidth=0.8
        )

        axes[0].set_ylabel(
            "Vertical velocity (mm/s)"
        )

        axes[0].set_title(
            f"{station} - Tohoku Surface-Wave Window"
        )

        axes[1].plot(
            time_minutes,
            transverse * 1000,
            linewidth=0.8
        )

        axes[1].set_ylabel(
            "Transverse velocity (mm/s)"
        )

        axes[1].set_xlabel(
            "Minutes since 06:25 UTC"
        )

        for ax in axes:
            ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            FIGURES / (
                f"15_{station}_surface_wave_velocity.png"
            ),
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()

        print("\nFigure saved successfully.")

    except Exception as error:

        print(
            f"\nERROR processing {station}: {error}"
        )

# =====================================================
# 5. SAVE FINAL RESULTS
# =====================================================

if results:

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS / "06_tohoku_pgv_dynamic_stress.csv",
        index=False
    )

    print("\n====================================")
    print("FINAL STATION COMPARISON")
    print("====================================")

    print(
        results_df.to_string(index=False)
    )

    print("\nResults saved:")
    print(
        RESULTS / "06_tohoku_pgv_dynamic_stress.csv"
    )

else:

    print("\nNo stations processed successfully.")

# =====================================================
# 6. FINISH
# =====================================================

print("\n====================================")
print("SCRIPT 06 COMPLETED")
print("====================================")
