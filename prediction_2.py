# ============================================================
# Chinese GP – Race-Level Rank Prediction (v1 FROZEN)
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
ALPHA = 0.7   # FIXED for all races (DO NOT CHANGE)

# ============================================================
# 1. LOAD 2024 CHINESE GP RACE DATA
# ============================================================

print("Loading 2024 Chinese GP race data...")

session_2024 = fastf1.get_session(2024, "China", "R")
session_2024.load(laps=True)

laps = session_2024.laps

# Keep only clean racing laps
clean_laps = (
    laps
    .pick_quicklaps()                 # removes SC / VSC / slow laps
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
    .median()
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
# 4. MANUAL 2025 CHINESE GP INPUTS
# ============================================================
# ⚠️ ENTER QUALIFYING RANKS AFTER REMOVING ROOKIES ⚠️

drivers_2025 = pd.DataFrame({
    "Driver": [
        "PIA","RUS","NOR","VER","HAM","LEC",
        "TSU","ALB","OCO","HUL","ALO","STR","SAI","GAS"
    ],
    "Team": [
        "McLaren", "Mercedes", "McLaren", "Red Bull Racing","Ferrari", "Ferrari",
        "RB","Williams", "Haas F1 Team", "Kick Sauber", "Aston Martin", "Aston Martin", "Williams", "Alpine"
    ],
    # 🔁 REPLACE WITH ACTUAL 2025 CHINA QUALIFYING RANKS (FILTERED)
    "QualiRank": [
        1, 2, 3, 4, 5, 6,
        7, 8, 9, 10, 11, 12, 13, 14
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
        f"❌ These drivers are not present in 2024 Chinese GP race data: {unknown}"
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

# Rank-normalize race skill (0–1, lower = better)
drivers_2025["RaceSkillPercentile"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(method="average", ascending=True)
    / len(drivers_2025)
)

# Normalize qualifying rank (0–1, lower = better)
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

print("\n🏁 CHINESE GP 2025 – PREDICTED FINISHING ORDER (v1 FROZEN)\n")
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
