#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 02:58:18 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from obspy import UTCDateTime, read_inventory
from obspy.clients.fdsn import Client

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

FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

client = Client("EARTHSCOPE")

# Compare anomalous MPH with reference station PBMO
stations = ["MPH", "PBMO"]

event_time = UTCDateTime("2011-03-11T05:46:24")
channel_name = "BHZ"

frequencies = np.logspace(-3, 0, 400)
check_freqs = [0.00833, 0.02, 0.05, 0.10, 1.0]

stage_rows = []
summary_rows = []
curves = {}

# ====================================================
# 2. FUNCTION TO SELECT THE HISTORICAL CHANNEL
# ====================================================

def get_channel(inventory, station):
    for net in inventory:
        if net.code != "NM":
            continue

        for sta in net:
            if sta.code != station:
                continue

            for ch in sta.channels:
                if (
                    ch.code == channel_name
                    and ch.start_date <= event_time
                    and (
                        ch.end_date is None
                        or event_time <= ch.end_date
                    )
                ):
                    return ch

    raise ValueError(
        f"No historical BHZ response for {station}"
    )


# ====================================================
# 3. READ METADATA AND INSPECT RESPONSE STAGES
# ====================================================

for station in stations:

    print("\n" + "=" * 55)
    print("STATION:", station)
    print("=" * 55)

    xml_file = DATA / f"{station}_response.xml"

    if not xml_file.exists():
        print("Missing saved metadata:", xml_file)
        continue

    inv = read_inventory(str(xml_file))
    ch = get_channel(inv, station)
    resp = ch.response
    sens = resp.instrument_sensitivity

    print("\nChannel:", ch.code)
    print("Location:", repr(ch.location_code))
    print("Epoch:", ch.start_date, "to", ch.end_date)
    print("Overall sensitivity:", sens.value)
    print("Sensitivity frequency:", sens.frequency)
    print("Sensitivity units:",
          sens.input_units, "->", sens.output_units)

    # ----------------------------------------------
    # Inspect each response stage
    # ----------------------------------------------

    gain_product = 1.0
    all_gains_present = True

    for stage in resp.response_stages:

        gain = stage.stage_gain
        gain_frequency = stage.stage_gain_frequency

        print("\nStage:", stage.stage_sequence_number)
        print("Type:", type(stage).__name__)
        print("Gain:", gain)
        print("Gain frequency:", gain_frequency)
        print("Input units:", stage.input_units)
        print("Output units:", stage.output_units)

        if gain is not None:
            gain_product *= gain
        else:
            all_gains_present = False

        normalization = getattr(
            stage, "normalization_factor", None
        )

        normalization_frequency = getattr(
            stage, "normalization_frequency", None
        )

        if normalization is not None:
            print("PAZ normalization:", normalization)
            print(
                "Normalization frequency:",
                normalization_frequency
            )

        stage_rows.append({
            "Station": station,
            "Stage": stage.stage_sequence_number,
            "Stage_Type": type(stage).__name__,
            "Stage_Gain": gain,
            "Stage_Gain_Frequency": gain_frequency,
            "Input_Units": stage.input_units,
            "Output_Units": stage.output_units,
            "Normalization_Factor": normalization,
            "Normalization_Frequency":
                normalization_frequency
        })

    print("\nProduct of stage gains:",
          gain_product if all_gains_present else "Incomplete")

    # A product of stage gains is diagnostic only:
    # it does not necessarily equal sensitivity
    # because gains may be specified at different
    # frequencies and frequency responses matter.

    # ----------------------------------------------
    # Evaluate the complete response
    # ----------------------------------------------

    response_values = (
        resp.get_evalresp_response_for_frequencies(
            frequencies,
            output="VEL"
        )
    )

    curves[station] = np.abs(response_values)

    selected_values = (
        resp.get_evalresp_response_for_frequencies(
            check_freqs,
            output="VEL"
        )
    )

    print("\nRESPONSE MAGNITUDES")

    for freq, value in zip(
        check_freqs, selected_values
    ):
        print(
            f"{freq:.5f} Hz: {abs(value):.6e}"
        )

    # Compare at the reported sensitivity frequency.
    reference_value = abs(
        resp.get_evalresp_response_for_frequencies(
            [sens.frequency],
            output="VEL"
        )[0]
    )

    ratio = reference_value / sens.value

    print("\nReported sensitivity:",
          f"{sens.value:.6e}")

    print("Evaluated response at reference frequency:",
          f"{reference_value:.6e}")

    print("Evaluated / reported ratio:",
          f"{ratio:.6e}")

    summary_rows.append({
        "Station": station,
        "Reported_Sensitivity": sens.value,
        "Sensitivity_Frequency_Hz": sens.frequency,
        "Evaluated_At_Reference_Frequency":
            reference_value,
        "Evaluated_to_Reported_Ratio": ratio,
        "Product_of_Stage_Gains":
            gain_product if all_gains_present else np.nan
    })


# ====================================================
# 4. SAVE STAGE AND RESPONSE SUMMARIES
# ====================================================

stage_df = pd.DataFrame(stage_rows)
summary_df = pd.DataFrame(summary_rows)

stage_df.to_csv(
    RESULTS / "09_response_stage_details.csv",
    index=False
)

summary_df.to_csv(
    RESULTS / "09_response_sensitivity_check.csv",
    index=False
)

print("\n" + "=" * 55)
print("SENSITIVITY COMPARISON")
print("=" * 55)

print(summary_df.to_string(index=False))

# ====================================================
# 5. FIGURE 21: MPH VS PBMO RESPONSE
# ====================================================

if len(curves) == 2:

    fig, ax = plt.subplots(figsize=(9, 5))

    for station in stations:
        ax.loglog(
            frequencies,
            curves[station],
            label=station
        )

    ax.axvspan(
        0.02, 0.10,
        color="gray",
        alpha=0.15,
        label="Analysis band"
    )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(
        "Velocity response magnitude "
        "[counts / (m/s)]"
    )

    ax.set_title(
        "MPH vs PBMO: 2011 BHZ Instrument Response"
    )

    ax.legend()
    ax.grid(which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        FIGURES / "21_MPH_PBMO_response_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # ----------------------------------------------
    # Figure 22: response magnitude ratio
    # ----------------------------------------------

    ratio_curve = curves["MPH"] / curves["PBMO"]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.semilogx(
        frequencies,
        ratio_curve
    )

    ax.axvspan(
        0.02, 0.10,
        color="gray",
        alpha=0.15
    )

    ax.axhline(
        1.0,
        linestyle="--",
        color="black"
    )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("MPH / PBMO response magnitude")
    ax.set_title(
        "Historical Instrument-Response Magnitude Ratio"
    )
    ax.grid(which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        FIGURES / "22_MPH_PBMO_response_ratio.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

# ====================================================
# 6. FETCH A FRESH COPY OF MPH METADATA
# ====================================================

print("\n" + "=" * 55)
print("CHECKING CURRENT EARTHSCOPE METADATA")
print("=" * 55)

try:
    fresh_inv = client.get_stations(
        network="NM",
        station="MPH",
        location="--",
        channel="BHZ",
        starttime=event_time,
        endtime=event_time + 60,
        level="response"
    )

    fresh_channel = get_channel(
        fresh_inv, "MPH"
    )

    fresh_resp = fresh_channel.response

    fresh_sens = (
        fresh_resp.instrument_sensitivity.value
    )

    saved_sens = summary_df.loc[
        summary_df["Station"] == "MPH",
        "Reported_Sensitivity"
    ].iloc[0]

    print("Saved overall sensitivity:", saved_sens)
    print("Fresh overall sensitivity:", fresh_sens)

    # Save fresh metadata separately for review.
    # This does NOT overwrite the original XML.
    fresh_inv.write(
        str(DATA / "MPH_response_fresh.xml"),
        format="STATIONXML"
    )

    # Compare the evaluated responses as well.
    saved_005 = float(np.interp(
        0.05, frequencies, curves["MPH"]
    ))

    fresh_005 = abs(
        fresh_resp.get_evalresp_response_for_frequencies(
            [0.05], output="VEL"
        )[0]
    )

    print("Saved response at 0.05 Hz:",
          f"{saved_005:.6e}")

    print("Fresh response at 0.05 Hz:",
          f"{fresh_005:.6e}")

    print(
        "Fresh/saved response ratio:",
        f"{fresh_005 / saved_005:.6e}"
    )

except Exception as error:
    print("Could not retrieve fresh metadata:", error)

# ====================================================
# 7. COMPLETION
# ====================================================

print("\n======================================")
print("SCRIPT 09 COMPLETED")
print("======================================")

print("Results saved in:", RESULTS)
print("Figures saved in:", FIGURES)

print("\nDo not modify MPH response gains yet.")
print("Do not use MPH for PGV or stress")
print("until its metadata are verified.")
