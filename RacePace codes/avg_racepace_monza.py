# ============================================================
# Compute Relative Average Race Pace – 2024 Italy GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 Italian GP race data...")

session = fastf1.get_session(2024, "Italy", "R")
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

AVG_RACE_PACE_2024_Italy = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace – 2024 Italian GP")
print("(Lower = better)\n")

for d, v in sorted(AVG_RACE_PACE_2024_Italy.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy this dictionary into the prediction file:\n")
print("AVG_RACE_PACE_2024_ITALY = {")
for d, v in AVG_RACE_PACE_2024_Italy.items():
    print(f'    "{d}": {v:.6f},')
print("}")



# AVG_RACE_PACE_2024_ITALY = {
#     "ALB": 1.001950,
#     "ALO": 0.999865,
#     "BOT": 1.015466,
#     "COL": 1.000536,
#     "GAS": 1.003775,
#     "HAM": 0.985429,
#     "HUL": 1.003504,
#     "LEC": 0.986130,
#     "MAG": 0.998816,
#     "NOR": 0.984657,
#     "OCO": 1.013105,
#     "PER": 0.995647,
#     "PIA": 0.983208,
#     "RIC": 1.001643,
#     "RUS": 0.992773,
#     "SAI": 0.988603,
#     "STR": 1.000135,
#     "TSU": 1.018117,
#     "VER": 0.984993,
#     "ZHO": 1.011249,
# }