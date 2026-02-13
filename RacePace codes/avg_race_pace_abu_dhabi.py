# ============================================================
# Compute Relative Average Race Pace – 2024 Abu Dhabi GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 Abu Dhabi GP race data...")

session = fastf1.get_session(2024, "Abu Dhabi", "R")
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

AVG_RACE_PACE_2024_Abu_Dhabi = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace – 2024 Abu Dhabi GP")
print("(Lower = better)\n")

for d, v in sorted(AVG_RACE_PACE_2024_Abu_Dhabi.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy this dictionary into the prediction file:\n")
print("AVG_RACE_PACE_2024_Abu_Dhabi = {")
for d, v in AVG_RACE_PACE_2024_Abu_Dhabi.items():
    print(f'    "{d}": {v:.6f},')
print("}")


# AVG_RACE_PACE_2024_Abu_Dhabi = {
#     "ALB": 1.003591,
#     "ALO": 1.000000,
#     "BOT": 1.002805,
#     "COL": 1.006546,
#     "DOO": 1.005726,
#     "GAS": 0.999543,
#     "HAM": 0.999376,
#     "HUL": 1.000981,
#     "LAW": 0.999119,
#     "LEC": 0.987655,
#     "MAG": 1.004104,
#     "NOR": 0.985492,
#     "PIA": 0.996972,
#     "RUS": 0.989016,
#     "SAI": 0.985832,
#     "STR": 1.002303,
#     "TSU": 1.001779,
#     "VER": 0.990053,
#     "ZHO": 1.003167,
# }