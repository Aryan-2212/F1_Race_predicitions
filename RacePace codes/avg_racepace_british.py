# ============================================================
# Compute Relative Average Race Pace – 2024 British GP
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 British GP race data...")

session = fastf1.get_session(2024, "Silverstone", "R")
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

# Race-wide median (normalization reference)
race_median = driver_median["LapTime_s"].median()

driver_median["RelativeAvgRacePace"] = (
    driver_median["LapTime_s"] / race_median
)

# Convert to dictionary
AVG_RACE_PACE_2024_SILVERSTONE = dict(
    zip(driver_median["Driver"], driver_median["RelativeAvgRacePace"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("\nRelative Average Race Pace (2024 British GP)")
print("(Lower = better, normalized by race median)\n")

for d, v in sorted(AVG_RACE_PACE_2024_SILVERSTONE.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy the dictionary below into the Silverstone prediction file:\n")
print("AVG_RACE_PACE_2024_SILVERSTONE = {")
for d, v in AVG_RACE_PACE_2024_SILVERSTONE.items():
    print(f'    "{d}": {v:.6f},')
print("}")


# (Lower = better, normalized by race median)
# AVG_RACE_PACE_2024_SILVERSTONE = {
    # "ALB": 1.002233,
    # "ALO": 1.000000,
    # "BOT": 1.009139,
    # "GAS": 1.000000,
    # "HAM": 0.989460,
    # "HUL": 0.999638,
    # "LEC": 0.996225,
    # "MAG": 1.002266,
    # "NOR": 0.989520,
    # "OCO": 1.008668,
    # "PER": 1.000319,
    # "PIA": 0.991364,
    # "RIC": 1.005024,
    # "RUS": 0.990953,
    # "SAI": 0.996134,
    # "SAR": 1.003099,
    # "STR": 0.998626,
    # "TSU": 1.001611,
    # "VER": 0.992143,
    # "ZHO": 1.000032,
# }