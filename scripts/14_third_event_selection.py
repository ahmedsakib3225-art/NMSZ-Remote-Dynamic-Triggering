#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 03:39:59 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from obspy.clients.fdsn.header import FDSNNoDataException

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
# 2. EARTHQUAKE INFORMATION
# =====================================================

# 2012 Indian Ocean Mw 8.6 mainshock
origin = UTCDateTime("2012-04-11T08:38:36")
event_lat = 2.327
event_lon = 93.063

# Mw 8.2 aftershock
aftershock_origin = UTCDateTime(
    "2012-04-11T10:43:09"
)

# Study-region center
nmsz_lat = 36.5
nmsz_lon = -89.75

# Assumed surface-wave group velocities
fast_velocity = 4.5  # km/s
reference_velocity = 3.5
slow_velocity = 3.0

# Limit initial verification to six candidates.
max_candidates_to_check = 6

print("========================================")
print("2012 INDIAN OCEAN EVENT SELECTION")
print("========================================")

# =====================================================
# 3. ESTIMATE SURFACE-WAVE ARRIVAL TIMES
# =====================================================

distance_m, _, _ = gps2dist_azimuth(
    event_lat, event_lon,
    nmsz_lat, nmsz_lon
)

distance_km = distance_m / 1000

arrival_rows = []

for speed in [
    fast_velocity,
    reference_velocity,
    slow_velocity
]:
    travel_seconds = distance_km / speed
    estimated_arrival = origin + travel_seconds

    arrival_rows.append({
        "Velocity_km_s": speed,
        "Travel_Time_minutes": travel_seconds / 60,
        "Estimated_Arrival_UTC": str(estimated_arrival)
    })

fast_arrival = origin + distance_km / fast_velocity
reference_arrival = origin + distance_km / reference_velocity
slow_arrival = origin + distance_km / slow_velocity

print("\nMainshock origin:", origin)
print("Epicentral distance:", round(distance_km, 2), "km")
print("Fast arrival:", fast_arrival)
print("Reference arrival:", reference_arrival)
print("Slow arrival:", slow_arrival)
print("Mw 8.2 aftershock origin:", aftershock_origin)

pd.DataFrame(arrival_rows).to_csv(
    RESULTS / "14_sumatra_arrival_estimates.csv",
    index=False
)

# =====================================================
# 4. DISCOVER HISTORICAL THREE-COMPONENT STATIONS
# =====================================================

print("\n========================================")
print("DISCOVERING APRIL 2012 NM STATIONS")
print("========================================")

inv = client.get_stations(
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

for net in inv:
    for sta in net:

        locations = {}

        for ch in sta.channels:
            # Check the channel's recording epoch
            if (
                ch.start_date is not None
                and ch.start_date > origin
            ):
                continue

            if (
                ch.end_date is not None
                and ch.end_date <= origin
            ):
                continue

            loc = ch.location_code or ""
            locations.setdefault(loc, set()).add(ch.code)

        for loc, codes in locations.items():

            if {"BHZ", "BHN", "BHE"}.issubset(codes):

                candidates.append({
                    "Station": sta.code,
                    "Location": loc,
                    "Latitude": sta.latitude,
                    "Longitude": sta.longitude
                })

candidate_columns = [
    "Station", "Location", "Latitude", "Longitude"
]

candidates_df = pd.DataFrame(
    candidates, columns=candidate_columns
).drop_duplicates(
    subset=["Station", "Location"]
)

if candidates_df.empty:
    raise RuntimeError(
        "No historical BHZ/BHN/BHE stations found."
    )

# Prefer stations used in our earlier analyses
priority = {
    "PVMO": 0,
    "PBMO": 1,
    "UTMT": 2,
    "SIUC": 3,
    "FVM": 4,
    "MPH": 5
}

candidates_df["Priority"] = (
    candidates_df["Station"]
    .map(priority)
    .fillna(10)
)

candidates_df = (
    candidates_df.sort_values(
        ["Priority", "Station", "Location"]
    )
    .reset_index(drop=True)
)

candidates_df.to_csv(
    RESULTS / "14_sumatra_station_candidates.csv",
    index=False
)

print("\nHistorical station candidates:")
print(candidates_df.to_string(index=False))

# =====================================================
# 5. CHECK ACTUAL DATA AND INSTRUMENT RESPONSES
# =====================================================

qc_rows = []

# Sample waveform interval surrounding the
# preliminary 3.5 km/s arrival estimate.
#
# This is an availability check, not a complete
# surface-wave analysis or phase arrival pick.

sample_start = reference_arrival - 15 * 60
sample_end = reference_arrival + 15 * 60

def response_ratio(channel):
    response = channel.response
    sensitivity = response.instrument_sensitivity

    if sensitivity is None:
        raise ValueError("Missing instrument sensitivity")

    if (
        sensitivity.value is None
        or sensitivity.value <= 0
        or not sensitivity.frequency
    ):
        raise ValueError("Invalid instrument sensitivity")

    calculated = abs(
        response.get_evalresp_response_for_frequencies(
            [sensitivity.frequency],
            output="VEL"
        )[0]
    )

    return calculated / sensitivity.value


def angle_difference(a, b):
    return abs((a - b + 180) % 360 - 180)


for _, row in candidates_df.head(
    max_candidates_to_check
).iterrows():

    station = row["Station"]
    location = row["Location"]

    print("\n----------------------------------------")
    print("Checking station:", station)
    print("Location:", repr(location))

    status = "Unavailable"
    reason = ""
    ratios = {}
    waveform_ok = False
    orientation_ok = False

    try:
        historical = client.get_stations(
            network="NM",
            station=station,
            location=location if location else "--",
            channel="BH?",
            starttime=origin,
            endtime=origin + 60,
            level="response"
        )

        selected = historical.select(
            station=station,
            location=location,
            time=origin
        )

        channel_metadata = {}

        for network in selected:
            for sta in network:
                for ch in sta.channels:
                    if (
                        ch.location_code == location
                        and ch.code in ["BHZ", "BHN", "BHE"]
                    ):
                        channel_metadata[ch.code] = ch

        required = ["BHZ", "BHN", "BHE"]

        if not all(
            code in channel_metadata for code in required
        ):
            raise ValueError("Missing component metadata")

        z = channel_metadata["BHZ"]
        n = channel_metadata["BHN"]
        e = channel_metadata["BHE"]

        orientation_ok = (
            abs(z.dip + 90) <= 5
            and angle_difference(n.azimuth, 0) <= 5
            and angle_difference(e.azimuth, 90) <= 5
            and abs(n.dip) <= 5
            and abs(e.dip) <= 5
        )

        ratios = {
            code: response_ratio(channel_metadata[code])
            for code in required
        }

        ratio_ok = all(
            np.isfinite(ratio)
            and 0.8 <= ratio <= 1.2
            for ratio in ratios.values()
        )

        # Download a short three-component sample
        sample = client.get_waveforms(
            network="NM",
            station=station,
            location=location if location else "--",
            channel="BH?",
            starttime=sample_start,
            endtime=sample_end
        )

        for code in required:
            matches = sample.select(
                station=station,
                location=location,
                channel=code
            )

            if len(matches) != 1:
                raise ValueError(
                    f"{code}: expected one continuous trace, "
                    f"found {len(matches)}"
                )

            trace = matches[0]

            # Allow one-sample timestamp offsets.
            dt = 1 / trace.stats.sampling_rate

            if (
                trace.stats.starttime > sample_start + dt
                or trace.stats.endtime < sample_end - dt
            ):
                raise ValueError(
                    f"{code}: incomplete sample coverage"
                )

        if sample.get_gaps():
            raise ValueError("Sample gaps or overlaps")

        waveform_ok = True

        if not orientation_ok:
            status = "Review"
            reason = "Unusual channel orientation"

        elif not ratio_ok:
            status = "Review"
            reason = "Response sensitivity mismatch"

        else:
            status = "Candidate usable"
            reason = "Initial data and response checks passed"

        # Save sample and response metadata
        tag = f"{station}_{location}" if location else station

        sample.write(
            str(DATA / f"{tag}_availability_sample.mseed"),
            format="MSEED"
        )

        historical.write(
            str(DATA / f"{tag}_response.xml"),
            format="STATIONXML"
        )

    except FDSNNoDataException:
        reason = "No waveform data for sample interval"

    except Exception as error:
        reason = str(error)

    print("Status:", status)
    print("Reason:", reason)
    print("Response ratios:", ratios)

    qc_rows.append({
        "Station": station,
        "Location": location,
        "Status": status,
        "Reason": reason,
        "Sample_Available": waveform_ok,
        "Orientation_OK": orientation_ok,
        "BHZ_Response_Ratio": ratios.get("BHZ", np.nan),
        "BHN_Response_Ratio": ratios.get("BHN", np.nan),
        "BHE_Response_Ratio": ratios.get("BHE", np.nan)
    })

# =====================================================
# 6. SAVE STATION AVAILABILITY TABLE
# =====================================================

qc_df = pd.DataFrame(qc_rows)

qc_df.to_csv(
    RESULTS / "14_sumatra_station_availability.csv",
    index=False
)

print("\n========================================")
print("STATION AVAILABILITY SUMMARY")
print("========================================")

print(qc_df.to_string(index=False))

usable = qc_df[
    qc_df["Status"] == "Candidate usable"
]

print("\nUsable candidates:", len(usable))

# =====================================================
# 7. FIGURE 34: ARRIVAL-TIME ESTIMATES
# =====================================================

fig, ax = plt.subplots(figsize=(10, 4))

reference_time = origin.datetime

arrivals = pd.DataFrame(arrival_rows)

ax.plot(
    arrivals["Velocity_km_s"],
    arrivals["Travel_Time_minutes"],
    "o-"
)

ax.set_xlabel("Assumed group velocity (km/s)")
ax.set_ylabel("Travel time from origin (minutes)")

ax.set_title(
    "2012 Indian Ocean Earthquake: "
    "Estimated Surface-Wave Travel Times"
)

ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    FIGURES / "34_sumatra_arrival_estimates.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 8. FIGURE 35: STATION AVAILABILITY
# =====================================================

fig, ax = plt.subplots(figsize=(9, 4))

station_labels = (
    qc_df["Station"] + " " + qc_df["Location"]
)

availability = (
    qc_df["Status"] == "Candidate usable"
).astype(int)

ax.bar(station_labels, availability)

ax.set_ylim(0, 1.2)
ax.set_yticks([0, 1])
ax.set_yticklabels(
    ["Unavailable / review", "Candidate usable"]
)

ax.set_ylabel("Initial QC status")
ax.set_xlabel("Station")
ax.set_title(
    "2012 Indian Ocean Event: NM Station Availability"
)

ax.grid(axis="y", alpha=0.25)
fig.tight_layout()

fig.savefig(
    FIGURES / "35_sumatra_station_availability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 9. COMPLETION MESSAGE
# =====================================================

print("\n========================================")
print("SCRIPT 14 COMPLETED")
print("========================================")

print("\nFigures:")
print("34_sumatra_arrival_estimates.png")
print("35_sumatra_station_availability.png")

print("\nResults:")
print("14_sumatra_arrival_estimates.csv")
print("14_sumatra_station_candidates.csv")
print("14_sumatra_station_availability.csv")

print("\nIMPORTANT:")
print("These are estimated arrivals, not picks.")
print("The station sample does not establish")
print("complete event-window data availability.")
print("The Mw 8.2 aftershock may overlap")
print("the later mainshock wave train.")
