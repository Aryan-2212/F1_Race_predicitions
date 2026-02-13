# ============================================================
# Compute Relative Average Race Pace – 2024 São Paulo GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 São Paulo GP race data...")

session = fastf1.get_session(2024, "São Paulo", "R")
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

AVG_RACE_PACE_2024_São_Paulo = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace – 2024 São Paulo GP")
print("(Lower = better)\n")

for d, v in sorted(AVG_RACE_PACE_2024_São_Paulo.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy this dictionary into the prediction file:\n")
print("AVG_RACE_PACE_2024_São Paulo = {")
for d, v in AVG_RACE_PACE_2024_São_Paulo.items():
    print(f'    "{d}": {v:.6f},')
print("}")



# AVG_RACE_PACE_2024_São Paulo = {
#     "ALO": 0.997746,
#     "GAS": 0.993415,
#     "HAM": 0.999953,
#     "HUL": 1.005885,
#     "LEC": 0.998398,
#     "NOR": 0.996512,
#     "OCO": 0.999312,
#     "PIA": 1.000047,
#     "RUS": 0.995823,
#     "SAI": 1.012114,
#     "TSU": 1.001376,
#     "VER": 0.992608,
# }