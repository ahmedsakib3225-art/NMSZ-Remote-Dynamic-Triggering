#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 10:25:42 2026

@author: asakib
"""


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# SCRIPT 19: USGS CATALOG QUALITY AUDIT
# =====================================================

PROJECT = Path(
    "/Users/asakib/Documents/First Semester/"
    "Global Seismology/Project"
)

DATA = PROJECT / "data"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

CATALOG = DATA / "NMSZ_2008_2013_USGS.csv"

if not CATALOG.is_file():
    raise FileNotFoundError(
        f"Catalog not found:\n{CATALOG}\n"
        "Check the filename and data folder."
    )

# =====================================================
# 1. READ ORIGINAL CATALOG
# =====================================================

raw = pd.read_csv(CATALOG)
df = raw.copy()

required = [
    "time", "latitude", "longitude", "depth", "mag"
]

missing_columns = [
    col for col in required if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["time"] = pd.to_datetime(
    df["time"], errors="coerce", utc=True
)

for col in ["latitude", "longitude", "depth", "mag"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("=" * 60)
print("SCRIPT 19: USGS CATALOG SCIENTIFIC AUDIT")
print("=" * 60)

print("\nTotal original records:", len(df))
print("Available columns:")
print(list(df.columns))

# =====================================================
# 2. MISSING VALUES AND DUPLICATES
# =====================================================

print("\n--- MISSING VALUES ---")
print(df.isna().sum().to_string())

print("\n--- DUPLICATES ---")

if "id" in df.columns:
    duplicate_id = df["id"].notna() & df["id"].duplicated(
        keep=False
    )
    print("Rows with duplicated non-null IDs:",
          int(duplicate_id.sum()))
else:
    duplicate_id = pd.Series(False, index=df.index)
    print("Event ID column not available.")

duplicate_rows = df.duplicated(
    subset=["time", "latitude", "longitude", "depth", "mag"],
    keep=False
)

print("Rows with duplicate event attributes:",
      int(duplicate_rows.sum()))

df.loc[
    duplicate_id | duplicate_rows
].to_csv(
    RESULTS / "19_possible_duplicates.csv",
    index=False
)

# =====================================================
# 3. EVENT CLASSIFICATION
# =====================================================

print("\n--- EVENT TYPES ---")

if "type" in df.columns:
    print(
        df["type"].fillna("Missing")
        .value_counts().to_string()
    )

    non_earthquakes = df[
        df["type"].fillna("").str.lower().str.strip()
        != "earthquake"
    ]

    print("Records not classified as earthquake:",
          len(non_earthquakes))
else:
    non_earthquakes = df.iloc[0:0]
    print("No 'type' column. Cannot verify event types.")

non_earthquakes.to_csv(
    RESULTS / "19_non_earthquake_records.csv",
    index=False
)

# =====================================================
# 4. MAGNITUDE TYPES
# =====================================================

print("\n--- MAGNITUDE TYPES ---")

if "magType" in df.columns:
    print(
        df["magType"].fillna("Missing")
        .value_counts().to_string()
    )
else:
    print("No magType column.")

print("\nMagnitude range:")
print(df["mag"].min(), "to", df["mag"].max())

# =====================================================
# 5. TIME AND GEOGRAPHIC COVERAGE
# =====================================================

print("\n--- CATALOG COVERAGE ---")

print("Start:", df["time"].min())
print("End:  ", df["time"].max())

print("Latitude range:",
      df["latitude"].min(), "to", df["latitude"].max())

print("Longitude range:",
      df["longitude"].min(), "to", df["longitude"].max())

print("Depth range (km):",
      df["depth"].min(), "to", df["depth"].max())

valid_location = (
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
)

valid_time = (
    df["time"].ge(pd.Timestamp(
        "2008-01-01", tz="UTC"
    ))
    & df["time"].lt(pd.Timestamp(
        "2014-01-01", tz="UTC"
    ))
)

invalid = df[
    ~valid_location
    | ~valid_time
    | df[required].isna().any(axis=1)
]

invalid.to_csv(
    RESULTS / "19_invalid_or_missing_records.csv",
    index=False
)

print("Records with invalid/missing required data:",
      len(invalid))

# =====================================================
# 6. MAGNITUDE COUNTS BY YEAR
# =====================================================

valid = df[
    valid_location
    & valid_time
    & df[required].notna().all(axis=1)
].copy()

valid["Year"] = valid["time"].dt.year

annual = valid.groupby("Year").agg(
    Total=("mag", "size"),
    M_ge_1_6=("mag", lambda x: int((x >= 1.6).sum())),
    M_ge_1_7=("mag", lambda x: int((x >= 1.7).sum())),
    M_ge_1_8=("mag", lambda x: int((x >= 1.8).sum()))
)

annual.to_csv(
    RESULTS / "19_annual_catalog_audit.csv"
)

print("\n--- ANNUAL EVENT COUNTS ---")
print(annual.to_string())

# =====================================================
# 7. REVIEW EARTHQUAKES USED IN THREE EVENT TESTS
# =====================================================

arrivals = {
    "Maule 2010":
        "2010-02-27T07:13:21.508775Z",
    "Tohoku 2011":
        "2011-03-11T06:34:46Z",
    "Indian Ocean 2012":
        "2012-04-11T09:53:20.523785Z"
}

event_rows = []

for name, timestamp in arrivals.items():

    arrival = pd.Timestamp(timestamp)
    before = arrival - pd.Timedelta(days=7)
    after = arrival + pd.Timedelta(days=7)

    subset = valid[
        valid["time"].ge(before)
        & valid["time"].lt(after)
        & valid["mag"].ge(1.6)
    ].copy()

    subset["Target_Event"] = name
    subset["Relative_Days"] = (
        (subset["time"] - arrival)
        .dt.total_seconds() / 86400
    )

    event_rows.append(subset)

event_review = pd.concat(
    event_rows, ignore_index=True
)

event_review.to_csv(
    RESULTS / "19_target_window_event_review.csv",
    index=False
)

print("\n--- TARGET WINDOW EVENT REVIEW ---")

columns = [
    "Target_Event", "time", "mag",
    "latitude", "longitude", "Relative_Days"
]

if "id" in event_review.columns:
    columns.insert(1, "id")

print(event_review[columns].to_string(index=False))

# =====================================================
# 8. FIGURE 50: CATALOG EPICENTER DISTRIBUTION
# =====================================================

fig, ax = plt.subplots(figsize=(9, 8))

ax.scatter(
    valid["longitude"],
    valid["latitude"],
    s=12,
    alpha=0.4,
    label="All valid catalog records"
)

target = event_review[
    event_review["Target_Event"] == "Indian Ocean 2012"
]

ax.scatter(
    target["longitude"],
    target["latitude"],
    s=90,
    facecolors="none",
    edgecolors="red",
    linewidths=1.5,
    label="2012 target-window events"
)

ax.set_xlabel("Longitude (degrees)")
ax.set_ylabel("Latitude (degrees)")
ax.set_title("NMSZ Catalog: Epicenter Coverage")
ax.set_aspect("equal", adjustable="datalim")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(
    FIGURES / "50_catalog_spatial_audit.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# =====================================================
# 9. FIGURE 51: MAGNITUDE-TYPE COMPARISON
# =====================================================

if "magType" in valid.columns:

    mag_counts = (
        valid["magType"].fillna("Missing")
        .value_counts()
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        mag_counts.index.astype(str),
        mag_counts.values
    )

    ax.set_xlabel("Reported magnitude type")
    ax.set_ylabel("Number of events")
    ax.set_title("USGS Catalog: Magnitude Types")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        FIGURES / "51_catalog_magnitude_types.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

# =====================================================
# 10. SAVE QUALITY-CONTROL SUMMARY
# =====================================================

audit = {
    "Original_Records": len(df),
    "Valid_Records": len(valid),
    "Invalid_or_Missing_Records": len(invalid),
    "Duplicated_ID_Rows": int(duplicate_id.sum()),
    "Duplicated_Attribute_Rows": int(duplicate_rows.sum()),
    "Non_Earthquake_Rows":
        len(non_earthquakes) if "type" in df else np.nan,
    "Magnitude_Types":
        valid["magType"].nunique()
        if "magType" in valid else np.nan,
    "Min_Latitude": valid["latitude"].min(),
    "Max_Latitude": valid["latitude"].max(),
    "Min_Longitude": valid["longitude"].min(),
    "Max_Longitude": valid["longitude"].max(),
    "Original_Search_Bounds_Verified": False
}

pd.DataFrame([audit]).to_csv(
    RESULTS / "19_catalog_audit_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("SCRIPT 19 COMPLETED")
print("=" * 60)

print("\nAudit summary:")
print(pd.DataFrame([audit]).to_string(index=False))

print("\nOriginal catalog was NOT modified.")
print("Original search bounds require separate verification.")

print("\nSaved:")
print("19_catalog_audit_summary.csv")
print("19_annual_catalog_audit.csv")
print("19_target_window_event_review.csv")
print("19_possible_duplicates.csv")
print("19_non_earthquake_records.csv")
print("19_invalid_or_missing_records.csv")
print("50_catalog_spatial_audit.png")
print("51_catalog_magnitude_types.png (if available)")
