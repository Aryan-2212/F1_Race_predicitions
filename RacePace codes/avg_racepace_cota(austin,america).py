# ============================================================
# Compute Relative Average Race Pace – 2024 United States GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 United States GP race data...")

session = fastf1.get_session(2024, "United States", "R")
session.load(laps=True)

laps = session.laps

# ------------------------------------------------------------
# Clean racing laps
# ------------------------------------------------------------

clean_laps = (
    laps
    .pick_quicklaps()
    .loc[laps["LapTime"].notna()]
    .copy()
)

clean_laps["LapTime_s"] = clean_laps["LapTime"].dt.total_seconds()

# ------------------------------------------------------------
# Median lap time per driver
# ------------------------------------------------------------

driver_median = (
    clean_laps
    .groupby("Driver")["LapTime_s"]
    .median()
    .reset_index()
)

race_median = driver_median["LapTime_s"].median()

driver_median["RelativeAvgRacePace"] = (
    driver_median["LapTime_s"] / race_median
)

AVG_RACE_PACE_2024_United_States = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace – 2024 United States GP")
print("(Lower = better)\n")

for d, v in sorted(AVG_RACE_PACE_2024_United_States.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy this dictionary into the prediction file:\n")
print("AVG_RACE_PACE_2024_United States = {")
for d, v in AVG_RACE_PACE_2024_United_States.items():
    print(f'    "{d}": {v:.6f},')
print("}")


# AVG_RACE_PACE_2024_United States = {
#     "ALB": 1.008973,
#     "ALO": 1.002979,
#     "BOT": 1.006118,
#     "COL": 1.000119,
#     "GAS": 1.001741,
#     "HUL": 0.997473,
#     "LAW": 1.000000,
#     "LEC": 0.985178,
#     "MAG": 0.997493,
#     "NOR": 0.989828,
#     "OCO": 1.008376,
#     "PER": 0.994668,
#     "PIA": 0.989619,
#     "RUS": 0.993688,
#     "SAI": 0.985018,
#     "STR": 1.006466,
#     "TSU": 1.004019,
#     "VER": 0.985899,
#     "ZHO": 1.008540,
# }