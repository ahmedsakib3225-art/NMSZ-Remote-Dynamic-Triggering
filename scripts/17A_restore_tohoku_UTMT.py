#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 03:55:36 2026

@author: asakib
"""


from pathlib import Path
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

# Project location
PROJECT = Path(
    "/Users/asakib/Documents/First Semester/"
    "Global Seismology/Project"
)

DATA = PROJECT / "data" / "tohoku_waveforms"
DATA.mkdir(parents=True, exist_ok=True)

# Historical Tohoku recording
start = UTCDateTime("2011-03-11T05:46:24")
end = start + 3 * 3600

client = Client("EARTHSCOPE")

print("Downloading Tohoku UTMT waveforms...")

st = client.get_waveforms(
    network="NM",
    station="UTMT",
    location="01",
    channel="BH?",
    starttime=start,
    endtime=end
)

print(st)

# Check that three components exist
for channel in ["BHZ", "BHN", "BHE"]:
    if len(st.select(channel=channel)) != 1:
        raise ValueError(
            f"Missing or duplicated {channel}"
        )

if st.get_gaps():
    raise ValueError("Waveform gaps or overlaps found")

# Download historical instrument response
inv = client.get_stations(
    network="NM",
    station="UTMT",
    location="01",
    channel="BH?",
    starttime=start,
    endtime=start + 60,
    level="response"
)

# Save with exact filenames required by Script 17
raw_file = DATA / "UTMT_01_raw.mseed"
xml_file = DATA / "UTMT_01_response.xml"

st.write(str(raw_file), format="MSEED")
inv.write(str(xml_file), format="STATIONXML")

print("\nFILES SAVED SUCCESSFULLY")
print(raw_file)
print(xml_file)

print("\nNow rerun Script 17.")
