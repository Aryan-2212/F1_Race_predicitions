# ============================================================
# Compute Relative Average Race Pace – 2024 Qatar GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 Qatar GP race data...")

session = fastf1.get_session(2024, "Qatar", "R")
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

AVG_RACE_PACE_2024_Qatar = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace – 2024 Qatar GP")
print("(Lower = better)\n")

for d, v in sorted(AVG_RACE_PACE_2024_Qatar.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy this dictionary into the prediction file:\n")
print("AVG_RACE_PACE_2024_Qatar = {")
for d, v in AVG_RACE_PACE_2024_Qatar.items():
    print(f'    "{d}": {v:.6f},')
print("}")



# AVG_RACE_PACE_2024_Qatar = {
#     "ALB": 1.011299,
#     "ALO": 1.000686,
#     "BOT": 1.009985,
#     "GAS": 0.995304,
#     "HAM": 1.000000,
#     "HUL": 1.013961,
#     "LAW": 1.011845,
#     "LEC": 0.987754,
#     "MAG": 1.001290,
#     "NOR": 0.987347,
#     "PER": 1.000267,
#     "PIA": 0.988230,
#     "RUS": 0.996780,
#     "SAI": 0.990817,
#     "TSU": 1.012775,
#     "VER": 0.985458,
#     "ZHO": 0.998965,
# }