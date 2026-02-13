# ============================================================
# Compute Relative Average Race Pace – 2024 Belgian GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 Belgian GP race data...")

session = fastf1.get_session(2024, "Belgium", "R")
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

AVG_RACE_PACE_2024_BELGIUM = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace – 2024 Belgian GP")
print("(Lower = better)\n")

for d, v in sorted(AVG_RACE_PACE_2024_BELGIUM.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy this dictionary into the prediction file:\n")
print("AVG_RACE_PACE_2024_BELGIUM = {")
for d, v in AVG_RACE_PACE_2024_BELGIUM.items():
    print(f'    "{d}": {v:.6f},')
print("}")



# AVG_RACE_PACE_2024_BELGIUM = {
#     "ALB": 1.000348,
#     "ALO": 1.002007,
#     "BOT": 1.004188,
#     "GAS": 1.004169,
#     "HAM": 0.989215,
#     "HUL": 1.004582,
#     "LEC": 0.990745,
#     "MAG": 1.003459,
#     "NOR": 0.990663,
#     "OCO": 1.002694,
#     "PER": 0.992679,
#     "PIA": 0.991057,
#     "RIC": 0.997489,
#     "RUS": 0.989536,
#     "SAI": 0.992862,
#     "SAR": 1.000000,
#     "STR": 1.004078,
#     "TSU": 1.002575,
#     "VER": 0.991364,
# }