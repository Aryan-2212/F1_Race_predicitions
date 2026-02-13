# ============================================================
# Compute Relative Average Race Pace – 2024 Las Vegas GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 Las Vegas GP race data...")

session = fastf1.get_session(2024, "Las Vegas", "R")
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

AVG_RACE_PACE_2024_Las_Vegas = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace – 2024 Las Vegas GP")
print("(Lower = better)\n")

for d, v in sorted(AVG_RACE_PACE_2024_Las_Vegas.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy this dictionary into the prediction file:\n")
print("AVG_RACE_PACE_2024_Las Vegas = {")
for d, v in AVG_RACE_PACE_2024_Las_Vegas.items():
    print(f'    "{d}": {v:.6f},')
print("}")



# AVG_RACE_PACE_2024_Las Vegas = {
#     "ALB": 1.007574,
#     "ALO": 1.000036,
#     "BOT": 1.008473,
#     "COL": 0.997597,
#     "GAS": 1.011053,
#     "HAM": 0.988231,
#     "HUL": 1.000483,
#     "LAW": 1.008772,
#     "LEC": 0.989211,
#     "MAG": 0.999964,
#     "NOR": 0.997618,
#     "OCO": 1.007604,
#     "PER": 0.996734,
#     "PIA": 0.996937,
#     "RUS": 0.991746,
#     "SAI": 0.990709,
#     "STR": 1.001488,
#     "TSU": 1.000051,
#     "VER": 0.992325,
#     "ZHO": 1.007909,
# }