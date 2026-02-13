# ============================================================
# Japanese GP – Race-Level Rank Prediction (v1.5 FINAL)
# Feature added: Average Position Change (Grid → Finish)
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
GAMMA = 0.10   # Position change (small, supportive)

# ============================================================
# 1. LOAD 2024 JAPANESE GP RACE DATA
# ============================================================

print("Loading 2024 Japanese GP race data...")

session_2024 = fastf1.get_session(2024, "Japan", "R")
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
# 5. MANUAL 2025 JAPANESE GP INPUTS
# ============================================================
# ⚠️ ENTER QUALIFYING RANKS AFTER REMOVING ROOKIES ⚠️

drivers_2025 = pd.DataFrame({
    "Driver": [
        "VER", "NOR", "PIA", "LEC", "RUS","HAM",
        "ALB", "GAS", "SAI", "ALO", "TSU", "HUL", "OCO", "STR"
    ],
    "Team": [
        "Red Bull Racing", "McLaren", "McLaren",
        "Ferrari", "Mercedes", "Ferrari", "Williams", "Alpine", "Williams", "Aston Martin",
        "Red Bull Racing", "Kick Sauber", "Haas F1 Team", "Aston Martin"
    ],
    "QualiRank": [
        1, 2, 3, 4, 5, 6,
        7, 8, 9, 10, 11, 12, 13, 14
    ]
})

# ============================================================
# 6. MANUAL POSITION CHANGE DICTIONARY (2024 JAPAN)
# ============================================================
# Positive = gained places, Negative = lost places
# DNFs / unreliable data → set to 0 (neutral)

POSITION_CHANGE_2024_JAPAN = {
    "ALB": -6.0,
    "ALO": -1.0,
    "GAS": 1.0,
    "HAM": -2.0,
    "HUL": 1.0,
    "LEC": 4.0,
    "NOR": -2.0,
    "OCO": 0.0,
    "PIA": -2.0,
    "RUS": 2.0,
    "SAI": 1.0,
    "STR": 4.0,
    "TSU": 0.0,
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

# Rank-normalize race skill (0–1, lower = better)
drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(method="average", ascending=True)
    / len(drivers_2025)
)

# Normalize qualifying rank (0–1, lower = better)
drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

# Load position change from dictionary (neutral if missing)
drivers_2025["PositionChange"] = (
    drivers_2025["Driver"]
    .map(POSITION_CHANGE_2024_JAPAN)
    .fillna(0)
)

# Normalize position change (higher gain = better)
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

print("\n🏁 JAPANESE GP 2025 – PREDICTED FINISHING ORDER (v1.5 FINAL)\n")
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
