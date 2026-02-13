# ============================================================
# Compute Relative Average Race Pace – 2024 Saudi GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 Saudi Arabian GP race data...")

session = fastf1.get_session(2024, "Saudi Arabia", "R")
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
# Compute median lap time per driver
# ------------------------------------------------------------

driver_median = (
    clean_laps
    .groupby("Driver")["LapTime_s"]
    .median()
    .reset_index()
)

# Race-wide median
race_median = driver_median["LapTime_s"].median()

driver_median["RelativeAvgRacePace"] = (
    driver_median["LapTime_s"] / race_median
)

# Convert to dictionary
AVG_RACE_PACE_2024_SAUDI = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace (2024 Saudi GP)")
print("(Lower = better, normalized by race median)\n")

for d, v in sorted(AVG_RACE_PACE_2024_SAUDI.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy the dictionary below into the main Saudi GP file:\n")
print("AVG_RACE_PACE_2024_SAUDI = {")
for d, v in AVG_RACE_PACE_2024_SAUDI.items():
    print(f'    "{d}": {v:.6f},')
print("}")



# AVG_RACE_PACE_2024_SAUDI = {
#     "ALB": 1.006167,
#     "ALO": 0.990152,
#     "BEA": 0.990253,
#     "BOT": 1.007830,
#     "GAS": 1.000000,
#     "HAM": 0.989947,
#     "HUL": 1.000000,
#     "LEC": 0.985332,
#     "MAG": 1.006041,
#     "NOR": 0.989228,
#     "OCO": 1.006452,
#     "PER": 0.980337,
#     "PIA": 0.989551,
#     "RIC": 1.009652,
#     "RUS": 0.990094,
#     "SAR": 1.007044,
#     "STR": 1.011284,
#     "TSU": 1.007165,
#     "VER": 0.979914,
#     "ZHO": 1.003231,
# }