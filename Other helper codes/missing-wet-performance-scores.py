import fastf1
import pandas as pd

# =====================================================
# SETUP
# =====================================================
fastf1.Cache.enable_cache("f1_cache")

# =====================================================
# 1. COMPUTE DRY PACE FROM AVG LAP TIMES
#    (example: Japan 2024 dry race)
# =====================================================
session = fastf1.get_session(2024, "Japan", "R")
session.load()

laps = session.laps[["Driver", "LapTime"]].dropna()
laps["LapTimeSec"] = laps["LapTime"].dt.total_seconds()

# Average dry pace per driver
dry_pace = laps.groupby("Driver")["LapTimeSec"].mean()

# =====================================================
# 2. GIVEN WET PERFORMANCE FACTORS (DO NOT CHANGE)
# =====================================================
wet_scores = {
    "OCO": 1.107564,
    "GAS": 1.108050,
    "TSU": 1.110052,
    "ALO": 1.110776,
    "STR": 1.110800,
    "VER": 1.116067,
    "MAG": 1.117380,
    "LEC": 1.118526,
    "RUS": 1.118872,
    "HAM": 1.119026,
    "PER": 1.121299,
    "BOT": 1.123308,
    "NOR": 1.135948
}

# =====================================================
# 3. MISSING DRIVERS → BASE DRIVER MAPPING
#    (same logic as your earlier approach)
# =====================================================
missing_base_pairs = {
    "PIA": "NOR",
    "SAI": "LEC",
    "HUL": "MAG",
    "ALB": "STR"
}

# =====================================================
# 4. COMPUTE WET SCORES FOR MISSING DRIVERS
#    USING DRY PACE RATIO
# =====================================================
for missing, base in missing_base_pairs.items():
    if (
        base in wet_scores and
        missing in dry_pace.index and
        base in dry_pace.index
    ):
        wet_scores[missing] = (
            wet_scores[base] *
            (dry_pace[missing] / dry_pace[base])
        )

# =====================================================
# 5. FINAL OUTPUT
# =====================================================
df_wet = (
    pd.DataFrame(
        wet_scores.items(),
        columns=["Driver", "WetPerformanceFactor"]
    )
    .sort_values("WetPerformanceFactor")  # lower = better in wet
    .reset_index(drop=True)
)

print("\n🌧️ FINAL WET PERFORMANCE FACTORS (WITH MISSING FILLED) 🌧️\n")
print(df_wet)


#    Driver  WetPerformanceFactor
# 0     HUL              1.102998
# 1     OCO              1.107564
# 2     GAS              1.108050
# 3     TSU              1.110052
# 4     ALO              1.110776
# 5     STR              1.110800
# 6     SAI              1.113958
# 7     VER              1.116067
# 8     MAG              1.117380
# 9     LEC              1.118526
# 10    RUS              1.118872
# 11    HAM              1.119026
# 12    PER              1.121299
# 13    BOT              1.123308
# 14    NOR              1.135948
# 15    PIA              1.141723
# 16    ALB              1.110800