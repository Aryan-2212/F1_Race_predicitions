import fastf1
import pandas as pd

# ============================================================
# SETUP
# ============================================================

fastf1.Cache.enable_cache("f1_cache")

SEASON = 2025

# Selected races: Monaco, Spain, Canada
RECENT_RACES = [
    "Monaco Grand Prix",
    "Spanish Grand Prix",
    "Canadian Grand Prix"
]

print("Computing recent form using races:")
for r in RECENT_RACES:
    print("-", r)
print()

# ============================================================
# 1. COLLECT FINISH POSITIONS
# ============================================================

records = []

for race in RECENT_RACES:
    try:
        session = fastf1.get_session(SEASON, race, "R")
        session.load()

        results = session.results

        for _, r in results.iterrows():
            records.append({
                "Driver": r["Abbreviation"],
                "FinishPos": r["Position"]
            })

    except Exception:
        print(f"⚠️ Skipping {race} due to data issue.")
        continue

df = pd.DataFrame(records)

# ============================================================
# 2. AGGREGATE RECENT FORM
# ============================================================

# Average finishing position across selected races
avg_finish = (
    df.groupby("Driver")["FinishPos"]
    .mean()
    .reset_index()
)

# Rank-normalize (lower finish = better form)
avg_finish["RecentFormPct"] = (
    avg_finish["FinishPos"]
    .rank(method="average", ascending=True) /
    len(avg_finish)
)

# ============================================================
# 3. OUTPUT DICTIONARY
# ============================================================

RECENT_FORM_2025 = dict(
    zip(avg_finish["Driver"], avg_finish["RecentFormPct"])
)

print("RECENT_FORM_2025 (Monaco + Spain + Canada)\n")

for d, v in sorted(RECENT_FORM_2025.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy-paste this dictionary into your model:\n")

print("RECENT_FORM_2025 = {")
for d, v in RECENT_FORM_2025.items():
    print(f'    "{d}": {v:.4f},')
print("}")

# LOWER==BETTER FORM
# RECENT_FORM_2025 = {
#     "ALB": 0.9750,
#     "ALO": 0.5500,
#     "ANT": 0.6500,
#     "BEA": 0.7250,
#     "BOR": 0.7250,
#     "COL": 0.8000,
#     "GAS": 0.9000,
#     "HAD": 0.3750,
#     "HAM": 0.2500,
#     "HUL": 0.3750,
#     "LAW": 0.6000,
#     "LEC": 0.1000,
#     "NOR": 0.3000,
#     "OCO": 0.4500,
#     "PIA": 0.0500,
#     "RUS": 0.1750,
#     "SAI": 0.5000,
#     "STR": 0.9750,
#     "TSU": 0.8500,
#     "VER": 0.1750,
# }