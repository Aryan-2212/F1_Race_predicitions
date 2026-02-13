# ============================================================
# Compute Relative Average Race Pace – 2024 Azerbaijan GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 Azerbaijan GP race data...")

session = fastf1.get_session(2024, "Azerbaijan", "R")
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

AVG_RACE_PACE_2024_Azerbaijan = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace – 2024 Azerbaijan GP")
print("(Lower = better)\n")

for d, v in sorted(AVG_RACE_PACE_2024_Azerbaijan.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy this dictionary into the prediction file:\n")
print("AVG_RACE_PACE_2024_Azerbaijan = {")
for d, v in AVG_RACE_PACE_2024_Azerbaijan.items():
    print(f'    "{d}": {v:.6f},')
print("}")


# AVG_RACE_PACE_2024_Azerbaijan = {
#     "ALB": 1.001819,
#     "ALO": 1.000649,
#     "BEA": 0.997502,
#     "BOT": 1.005751,
#     "COL": 1.001594,
#     "GAS": 1.006040,
#     "HAM": 0.996167,
#     "HUL": 0.997089,
#     "LEC": 0.990157,
#     "NOR": 0.999351,
#     "OCO": 1.009839,
#     "PER": 0.989867,
#     "PIA": 0.989358,
#     "RIC": 1.004177,
#     "RUS": 0.993373,
#     "SAI": 0.990166,
#     "STR": 1.004049,
#     "TSU": 1.019822,
#     "VER": 0.994433,
#     "ZHO": 1.010068,
# }
