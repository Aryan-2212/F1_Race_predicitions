# ============================================================
# Bahrain GP – Race-Level Rank Prediction (v1.5 FROZEN)
# No new features added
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

ALPHA = 0.65   # Race skill
BETA  = 0.25   # Qualifying
GAMMA = 0.10   # Position change

# ============================================================
# 1. LOAD 2024 BAHRAIN GP RACE DATA
# ============================================================

print("Loading 2024 Bahrain GP race data...")

session_2024 = fastf1.get_session(2024, "Bahrain", "R")
session_2024.load(laps=True)

laps = session_2024.laps

# ============================================================
# 2. CLEAN RACING LAPS
# ============================================================

clean_laps = (
    laps
    .pick_quicklaps()
    .loc[laps["LapTime"].notna()]
    .copy()
)

clean_laps["LapTime_s"] = clean_laps["LapTime"].dt.total_seconds()

# ============================================================
# 3. RACE SKILL (RELATIVE LAP PERFORMANCE)
# ============================================================

clean_laps["LapPerf"] = (
    clean_laps["LapTime_s"] /
    clean_laps.groupby("LapNumber")["LapTime_s"].transform("median")
)

race_skill_2024 = (
    clean_laps
    .groupby(["Driver", "Team"])["LapPerf"]
    .median()
    .reset_index()
    .rename(columns={"LapPerf": "RaceSkillScore"})
)

# ============================================================
# 4. MODEL TRAINING (RACE SKILL ONLY)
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
# 5. MANUAL 2025 BAHRAIN GP INPUTS
# ============================================================
# ⚠️ ENTER QUALIFYING RANKS AFTER REMOVING ROOKIES ⚠️

drivers_2025 = pd.DataFrame({
        "Driver": [
        "PIA", "LEC", "RUS", "GAS", "NOR",
        "VER", "SAI", "HAM", "TSU", "ALO",
        "OCO", "ALB", "HUL", "STR"
    ],
    "Team": [
        "McLaren", "Ferrari", "Mercedes", "Alpine", "McLaren",
        "Red Bull Racing", "Williams", "Ferrari", "Red Bull Racing", "Aston Martin",
        "Haas F1 Team", "Williams", "Kick Sauber", "Aston Martin"
    ],
    "QualiRank": [
         1, 2, 3, 4, 5, 6,
        7, 8, 9, 10, 11, 12, 13, 14
    ]
})

# ============================================================
# 6. MANUAL POSITION CHANGE DICTIONARY (2024 BAHRAIN)
# ============================================================
# Positive = gained places | Negative = lost places
# DNFs / unreliable → 0 (neutral)

POSITION_CHANGE_2024_BAHRAIN = {
    "ALB": -2.0,
    "ALO": -3.0,
    "GAS": 2.0,
    "HAM": 2.0,
    "HUL": -6.0,
    "LEC": -2.0,
    "NOR": 1.0,
    "OCO": 2.0,
    "PIA": 0.0,
    "RUS": -2.0,
    "SAI": 1.0,
    "STR": 2.0,
    "TSU": -3.0,
    "VER": 0.0,
}

# ============================================================
# 7. FILTER DRIVERS (LAP-BASED ONLY)
# ============================================================

train_drivers = set(race_skill_2024["Driver"])
drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(train_drivers)
].reset_index(drop=True)

# ============================================================
# 8. PREDICTION
# ============================================================

X_predict = drivers_2025[["Driver", "Team"]]
drivers_2025["PredictedRaceSkill"] = pipeline.predict(X_predict)

# Rank-normalize race skill
drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(method="average", ascending=True)
    / len(drivers_2025)
)

# Normalize qualifying rank
drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

# Position change lookup
drivers_2025["PositionChange"] = (
    drivers_2025["Driver"]
    .map(POSITION_CHANGE_2024_BAHRAIN)
    .fillna(0)
)

drivers_2025["PosChangePct"] = (
    1 - (
        drivers_2025["PositionChange"]
        .rank(method="average", ascending=False)
        / len(drivers_2025)
    )
)

# ============================================================
# 9. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    ALPHA * drivers_2025["RaceSkillPct"] +
    BETA  * drivers_2025["QualiPct"] +
    GAMMA * drivers_2025["PosChangePct"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 10. OUTPUT
# ============================================================

print("\n🏁 BAHRAIN GP 2025 – PREDICTED FINISHING ORDER (v1.5 FROZEN)\n")
print(
    drivers_2025[
        [
            "PredictedRank",
            "Driver",
            "Team",
            "QualiRank",
            "RaceSkillPct",
            "PosChangePct",
            "FinalScore"
        ]
    ]
)

# ============================================================
# END
# ============================================================
