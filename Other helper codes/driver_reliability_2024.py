# ============================================================
# Driver Reliability – 2024 Season (FINAL FIX)
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

SEASON = 2024
MIN_FINISH_RATIO = 0.90   # FIA-style classification

print(f"Computing driver reliability for {SEASON} season...\n")

schedule = fastf1.get_event_schedule(SEASON)
race_events = schedule[schedule["EventFormat"] != "testing"]

records = []

for _, row in race_events.iterrows():
    try:
        session = fastf1.get_session(SEASON, row["EventName"], "R")
        session.load()

        results = session.results

        # Winner's lap count
        winner_laps = results["Laps"].max()

        for _, r in results.iterrows():
            records.append({
                "Driver": r["Abbreviation"],
                "Finished": r["Laps"] >= MIN_FINISH_RATIO * winner_laps
            })

    except Exception:
        continue

df = pd.DataFrame(records)

reliability = (
    df.groupby("Driver")["Finished"]
    .agg(["sum", "count"])
    .reset_index()
)

reliability["FinishRate"] = reliability["sum"] / reliability["count"]

DRIVER_RELIABILITY_2024 = dict(
    zip(reliability["Driver"], reliability["FinishRate"])
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("Driver Reliability (Finish Rate – 2024)\n")

for d, v in sorted(DRIVER_RELIABILITY_2024.items(), key=lambda x: x[1], reverse=True):
    print(f"{d}: {v:.3f}")

print("\nCopy this dictionary into your Miami GP model:\n")
print("DRIVER_RELIABILITY_2024 = {")
for d, v in DRIVER_RELIABILITY_2024.items():
    print(f'    "{d}": {v:.4f},')
print("}")

# DRIVER_RELIABILITY_2024 = {
#     "ALB": 0.7083,
#     "ALO": 0.9583,
#     "GAS": 0.8333,
#     "HAM": 0.9167,
#     "HUL": 0.8750,
#     "LEC": 0.9583,
#     "NOR": 1.0000,
#     "OCO": 0.9167,
#     "PIA": 1.0000,
#     "RUS": 0.9167,
#     "SAI": 0.8750,
#     "STR": 0.8333,
#     "TSU": 0.8333,
#     "VER": 0.9583,
# }