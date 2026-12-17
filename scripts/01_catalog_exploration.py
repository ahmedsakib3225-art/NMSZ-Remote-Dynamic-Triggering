
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# 1. PROJECT DIRECTORIES
# =====================================================

PROJECT = Path(
    "/Users/asakib/Documents/First Semester/"
    "Global Seismology/Project"
)

DATA = PROJECT / "data"
FIGURES = PROJECT / "figures"
RESULTS = PROJECT / "results"

# Create folders if they do not exist
FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# =====================================================
# 2. LOAD EARTHQUAKE CATALOG
# =====================================================

catalog_file = DATA / "NMSZ_Tohoku_2011_catalog.csv"

df = pd.read_csv(catalog_file)

# Convert time to UTC datetime
df["time"] = pd.to_datetime(df["time"], utc=True)
df = df.sort_values("time")

# Approximate surface-wave arrival in the NMSZ
arrival = pd.Timestamp("2011-03-11 06:25:00", tz="UTC")

print("======================================")
print("NMSZ EARTHQUAKE CATALOG")
print("======================================")
print("Total earthquakes:", len(df))
print("Minimum magnitude:", df["mag"].min())
print("Maximum magnitude:", df["mag"].max())

# =====================================================
# 3. FIGURE 1: DAILY EARTHQUAKE COUNTS
# =====================================================

days = pd.date_range(
    "2011-02-09",
    "2011-03-18",
    freq="D",
    tz="UTC"
)

daily = df.set_index("time").resample("D").size()
daily = daily.reindex(days, fill_value=0)

fig, ax = plt.subplots(figsize=(10, 4))

ax.bar(daily.index, daily.values, width=0.8)

ax.axvline(
    arrival,
    color="red",
    linestyle="--",
    linewidth=2,
    label="Approx. surface-wave arrival"
)

ax.set_xlabel("Date (UTC)")
ax.set_ylabel("Earthquakes per day")
ax.set_title("NMSZ Daily Seismicity Around Tohoku")
ax.legend()
ax.grid(alpha=0.25)

fig.autofmt_xdate()
fig.tight_layout()

# Save figure
fig.savefig(
    FIGURES / "01_daily_seismicity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 4. FIGURE 2: CUMULATIVE EARTHQUAKE COUNTS
# =====================================================

fig, ax = plt.subplots(figsize=(10, 4))

ax.step(
    df["time"],
    np.arange(1, len(df) + 1),
    where="post"
)

ax.axvline(
    arrival,
    color="red",
    linestyle="--",
    linewidth=2,
    label="Approx. surface-wave arrival"
)

ax.set_xlabel("Date (UTC)")
ax.set_ylabel("Cumulative earthquakes")
ax.set_title("NMSZ Cumulative Seismicity")
ax.legend()
ax.grid(alpha=0.25)

fig.autofmt_xdate()
fig.tight_layout()

# Save figure
fig.savefig(
    FIGURES / "02_cumulative_seismicity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 5. FIGURE 3: MAGNITUDE DISTRIBUTION
# =====================================================

fig, ax = plt.subplots(figsize=(8, 4))

ax.hist(
    df["mag"].dropna(),
    bins=np.arange(0, 3.2, 0.2),
    edgecolor="black"
)

ax.set_xlabel("Magnitude")
ax.set_ylabel("Number of earthquakes")
ax.set_title("NMSZ Magnitude Distribution")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

# Save figure
fig.savefig(
    FIGURES / "03_magnitude_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# 6. SAVE NUMERICAL RESULTS
# =====================================================

summary = pd.DataFrame({
    "Metric": [
        "Total earthquakes",
        "Minimum magnitude",
        "Maximum magnitude",
        "First earthquake",
        "Last earthquake"
    ],
    "Value": [
        len(df),
        df["mag"].min(),
        df["mag"].max(),
        str(df["time"].min()),
        str(df["time"].max())
    ]
})

summary.to_csv(
    RESULTS / "01_catalog_summary.csv",
    index=False
)

# Save daily earthquake counts
daily_output = pd.DataFrame({
    "Date": daily.index.strftime("%Y-%m-%d"),
    "Earthquake_Count": daily.values
})

daily_output.to_csv(
    RESULTS / "01_daily_counts.csv",
    index=False
)

# =====================================================
# 7. COMPLETION MESSAGE
# =====================================================

print("\n======================================")
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("======================================")

print("\nFigures saved:")
print(FIGURES / "01_daily_seismicity.png")
print(FIGURES / "02_cumulative_seismicity.png")
print(FIGURES / "03_magnitude_distribution.png")

print("\nResults saved:")
print(RESULTS / "01_catalog_summary.csv")
print(RESULTS / "01_daily_counts.csv")
