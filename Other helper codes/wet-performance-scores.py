import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

MIN_LAPS = 10

# -----------------------------
# Load DRY race (Japan 2024)
# -----------------------------
dry_session = fastf1.get_session(2024, "Japan", "R")
dry_session.load()

dry_laps = (
    dry_session.laps
    .pick_quicklaps()
    [["Driver", "LapTime"]]
    .dropna()
)

dry_laps["LapTime (s)"] = dry_laps["LapTime"].dt.total_seconds()
dry_laps = dry_laps.groupby("Driver").filter(lambda x: len(x) >= MIN_LAPS)

dry_pace = dry_laps.groupby("Driver")["LapTime (s)"].mean()

# -----------------------------
# Load WET race (Japan 2022)
# -----------------------------
wet_session = fastf1.get_session(2022, "Japan", "R")
wet_session.load()

wet_laps = (
    wet_session.laps
    .pick_quicklaps()
    [["Driver", "LapTime"]]
    .dropna()
)

wet_laps["LapTime (s)"] = wet_laps["LapTime"].dt.total_seconds()
wet_laps = wet_laps.groupby("Driver").filter(lambda x: len(x) >= MIN_LAPS)

wet_pace = wet_laps.groupby("Driver")["LapTime (s)"].mean()

# -----------------------------
# Compute Wet Performance
# (ONLY drivers in both races)
# -----------------------------
wet_df = (
    pd.concat([wet_pace, dry_pace], axis=1, keys=["Wet", "Dry"])
    .dropna()
)

wet_df["WetPerformanceFactor"] = wet_df["Wet"] / wet_df["Dry"]

final_df = (
    wet_df[["WetPerformanceFactor"]]
    .sort_values("WetPerformanceFactor")  # lower = better in wet
    .reset_index()
)

print("\n🌧️ JAPAN WET PERFORMANCE FACTORS (MEASURED ONLY) 🌧️\n")
print(final_df)
