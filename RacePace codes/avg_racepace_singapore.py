# ============================================================
# Compute Relative Average Race Pace – 2024 Singapore+ GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 Singapore GP race data...")

session = fastf1.get_session(2024, "Singapore", "R")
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

AVG_RACE_PACE_2024_Singapore = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace – 2024 Singapore GP")
print("(Lower = better)\n")

for d, v in sorted(AVG_RACE_PACE_2024_Singapore.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy this dictionary into the prediction file:\n")
print("AVG_RACE_PACE_2024_Singapore = {")
for d, v in AVG_RACE_PACE_2024_Singapore.items():
    print(f'    "{d}": {v:.6f},')
print("}")


# AVG_RACE_PACE_2024_Singapore = {
#     "ALB": 1.006057,
#     "ALO": 0.998528,
#     "BOT": 1.010095,
#     "COL": 1.000697,
#     "GAS": 1.006614,
#     "HAM": 0.996167,
#     "HUL": 0.998569,
#     "LEC": 0.998933,
#     "MAG": 1.005890,
#     "NOR": 0.981201,
#     "OCO": 1.004851,
#     "PER": 0.999303,
#     "PIA": 0.994546,
#     "RIC": 1.002434,
#     "RUS": 0.994789,
#     "SAI": 0.997332,
#     "STR": 1.006098,
#     "TSU": 1.002541,
#     "VER": 0.983916,
#     "ZHO": 1.009604,
# }