# ============================================================
# Australian GP – Race-Level Rank Prediction (v1 FINAL)
# ============================================================

import fastf1
import pandas as pd
import numpy as np

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ============================================================
# 0. SETUP
# ============================================================

fastf1.Cache.enable_cache("f1_cache")

RANDOM_STATE = 42

# Fixed blending weight (USED FOR ALL RACES)
ALPHA = 0.7   # 70% race skill, 30% qualifying form

# ============================================================
# 1. LOAD 2024 AUSTRALIAN GP RACE DATA
# ============================================================

print("Loading 2024 Australian GP race data...")

session_2024 = fastf1.get_session(2024, "Australia", "R")
session_2024.load(laps=True)

laps = session_2024.laps

# Keep only clean racing laps
clean_laps = (
    laps
    .pick_quicklaps()                         # removes SC / VSC / slow laps
    .loc[laps["LapTime"].notna()]
    .copy()
)

# Convert lap times to seconds
clean_laps["LapTime_s"] = clean_laps["LapTime"].dt.total_seconds()

# ============================================================
# 2. RELATIVE LAP PERFORMANCE (RANK-SAFE)
# ============================================================

clean_laps["LapPerf"] = (
    clean_laps["LapTime_s"] /
    clean_laps.groupby("LapNumber")["LapTime_s"].transform("median")
)

# Aggregate to race-level skill per driver
race_skill_2024 = (
    clean_laps
    .groupby(["Driver", "Team"])["LapPerf"]
    .median()                                # robust to noise
    .reset_index()
    .rename(columns={"LapPerf": "RaceSkillScore"})
)

# ============================================================
# 3. MODEL: LEARN RACE SKILL STRUCTURE
# ============================================================

X_train = race_skill_2024[["Driver", "Team"]]
y_train = race_skill_2024["RaceSkillScore"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Driver", "Team"])
    ]
)

model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=RANDOM_STATE
)

pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", model)
])

print("Training race-skill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 4. MANUAL 2025 AUSTRALIAN GP INPUTS
# ============================================================
# ⚠️ REPLACE WITH REAL 2025 DATA WHEN AVAILABLE ⚠️

drivers_2025 = pd.DataFrame({
    "Driver": [
        "NOR", "PIA", "VER", "RUS", "TSU", "ALB",
        "LEC", "HAM", "GAS", "SAI", "ALO", "STR", "HUL", "OCO"
    ],
    "Team": [
        "McLaren", "McLaren", "Red Bull Racing", "Mercedes",
        "RB", "Williams", "Ferrari", "Ferrari",
        "Alpine", "Williams", "Aston Martin",
        "Aston Martin", "Kick Sauber", "Haas F1 Team"
    ],
    # Qualifying rank AFTER removing rookies (1 = best)
    "QualiRank": [
        1, 2, 3, 4, 5, 6, 7, 8,
        9, 10, 11, 12, 13, 14
    ]
})

# ============================================================
# 4A. SANITY CHECK – DRIVER MUST EXIST IN 2024 DATA
# ============================================================

train_drivers = set(race_skill_2024["Driver"])
input_drivers = set(drivers_2025["Driver"])

unknown = input_drivers - train_drivers
if unknown:
    raise ValueError(
        f"❌ These drivers are not present in 2024 Australian GP race data: {unknown}"
    )

# ============================================================
# 5. FILTER DRIVERS (REDUNDANT BUT SAFE)
# ============================================================

drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(train_drivers)
].reset_index(drop=True)

# ============================================================
# 6. PREDICT 2025 RACE SKILL
# ============================================================

X_predict = drivers_2025[["Driver", "Team"]]

# Raw race skill prediction
drivers_2025["PredictedRaceSkill"] = pipeline.predict(X_predict)

# ------------------------------------------------------------
# KEY FIX: RANK-NORMALIZE RACE SKILL (0–1, LOWER = BETTER)
# ------------------------------------------------------------

drivers_2025["RaceSkillPercentile"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(method="average", ascending=True)
    / len(drivers_2025)
)

# Normalize qualifying rank (0–1, LOWER = BETTER)
drivers_2025["NormQualiRank"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

# ============================================================
# 7. FINAL BLENDED SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    ALPHA * drivers_2025["RaceSkillPercentile"] +
    (1 - ALPHA) * drivers_2025["NormQualiRank"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 8. OUTPUT
# ============================================================

print("\n🏁 AUSTRALIAN GP 2025 – PREDICTED FINISHING ORDER (v1 FINAL)\n")
print(
    drivers_2025[
        [
            "PredictedRank",
            "Driver",
            "Team",
            "QualiRank",
            "RaceSkillPercentile",
            "FinalScore"
        ]
    ]
)

# ============================================================
# END
# ============================================================

# RESULTS
# core           INFO     Finished loading data for 19 drivers: ['55', '16', '4', '81', '11', '18', '22', '14', '27', '20', '23', '3', '10', '77', '24', '31', '63', '44', '1']
# Training race-skill model...

# 🏁 AUSTRALIAN GP 2025 – PREDICTED FINISHING ORDER (v1 FINAL)

#     PredictedRank Driver             Team  QualiRank  RaceSkillPercentile  FinalScore
# 0               1    NOR          McLaren          1             0.214286    0.171429
# 1               2    HAM          Ferrari          8             0.071429    0.221429
# 2               3    PIA          McLaren          2             0.285714    0.242857
# 3               4    LEC          Ferrari          7             0.142857    0.250000
# 4               5    RUS         Mercedes          4             0.357143    0.335714
# 5               6    VER  Red Bull Racing          3             0.500000    0.414286
# 6               7    ALO     Aston Martin         11             0.428571    0.535714
# 7               8    TSU               RB          5             0.642857    0.557143
# 8               9    STR     Aston Martin         12             0.571429    0.657143
# 9              10    SAI         Williams         10             0.785714    0.764286
# 10             11    HUL      Kick Sauber         13             0.714286    0.778571
# 11             12    ALB         Williams          6             1.000000    0.828571
# 12             13    GAS           Alpine          9             0.928571    0.842857
# 13             14    OCO     Haas F1 Team         14             0.857143    0.900000