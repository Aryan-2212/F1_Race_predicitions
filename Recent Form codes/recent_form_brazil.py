import fastf1
import pandas as pd

# ============================================================
# SETUP
# ============================================================

fastf1.Cache.enable_cache("f1_cache")

SEASON = 2025

# Selected races: Mexico City, Singapore, United States
RECENT_RACES = [
    "Singapore Grand Prix",
    "United States Grand Prix",
    "Mexico City Grand Prix"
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

print("RECENT_FORM_2025 (United States + Azerbaijan + Singapore)\n")

for d, v in sorted(RECENT_FORM_2025.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy-paste this dictionary into your model:\n")

print("RECENT_FORM_2025 = {")
for d, v in RECENT_FORM_2025.items():
    print(f'    "{d}": {v:.4f},')
print("}")

# LOWER = BETTER FORM
# RECENT_FORM_2025 = {
#     "ALB": 0.6250,
#     "ALO": 0.5000,
#     "ANT": 0.4000,
#     "BEA": 0.3500,
#     "BOR": 0.7500,
#     "COL": 0.9500,
#     "GAS": 1.0000,
#     "HAD": 0.6250,
#     "HAM": 0.3000,
#     "HUL": 0.8750,
#     "LAW": 0.8000,
#     "LEC": 0.1500,
#     "NOR": 0.0750,
#     "OCO": 0.7000,
#     "PIA": 0.2250,
#     "RUS": 0.2250,
#     "SAI": 0.8750,
#     "STR": 0.5500,
#     "TSU": 0.4500,
#     "VER": 0.0750,
# }