import fastf1
import pandas as pd

# ============================================================
# SETUP
# ============================================================

fastf1.Cache.enable_cache("f1_cache")

SEASON = 2025

RECENT_RACES = [
    "Saudi Arabian Grand Prix",
    "Miami Grand Prix",
    "Emilia Romagna Grand Prix"
]

print("Computing recent form for Monaco using races:")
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

print("RECENT_FORM_2025 (Saudi + Miami + Imola)\n")

for d, v in sorted(RECENT_FORM_2025.items(), key=lambda x: x[1]):
    print(f"{d}: {v:.4f}")

print("\nCopy-paste this dictionary into your Monaco GP model:\n")

print("RECENT_FORM_2025 = {")
for d, v in RECENT_FORM_2025.items():
    print(f'    "{d}": {v:.4f},')
print("}")


# LOWER == BETTER FORM
# RECENT_FORM_2025 = {
#     "ALB": 0.3095,
#     "ALO": 0.5238,
#     "ANT": 0.4762,
#     "BEA": 0.9048,
#     "BOR": 0.9524,
#     "COL": 0.8571,
#     "DOO": 1.0000,
#     "GAS": 0.7381,
#     "HAD": 0.4286,
#     "HAM": 0.3095,
#     "HUL": 0.6190,
#     "LAW": 0.6667,
#     "LEC": 0.2381,
#     "NOR": 0.1429,
#     "OCO": 0.7381,
#     "PIA": 0.0476,
#     "RUS": 0.1905,
#     "SAI": 0.3810,
#     "STR": 0.8095,
#     "TSU": 0.5714,
#     "VER": 0.0952,
# }