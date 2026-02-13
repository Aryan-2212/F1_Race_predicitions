# ============================================================
# Compute Relative Average Race Pace – 2024 Mexico GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 Mexico GP race data...")

session = fastf1.get_session(2024, "Mexico", "R")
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

AVG_RACE_PACE_2024_Mexico = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace – 2024 Mexico GP")
print("(Lower = better)\n")

for d, v in sorted(AVG_RACE_PACE_2024_Mexico.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy this dictionary into the prediction file:\n")
print("AVG_RACE_PACE_2024_Mexico = {")
for d, v in AVG_RACE_PACE_2024_Mexico.items():
    print(f'    "{d}": {v:.6f},')
print("}")


# AVG_RACE_PACE_2024_Mexico = {
#     "ALO": 1.012471,
#     "BOT": 1.011960,
#     "COL": 1.008034,
#     "GAS": 1.002599,
#     "HAM": 0.989641,
#     "HUL": 0.997401,
#     "LAW": 1.008113,
#     "LEC": 0.985715,
#     "MAG": 0.993956,
#     "NOR": 0.982367,
#     "OCO": 1.011412,
#     "PER": 1.002660,
#     "PIA": 0.992483,
#     "RUS": 0.992824,
#     "SAI": 0.985593,
#     "STR": 1.005922,
#     "VER": 0.991473,
#     "ZHO": 1.011144,
# }