# ============================================================
# Saudi GP – Race-Level Rank Prediction (v1.75)
# Feature added: Relative Average Race Pace (DICT-BASED)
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

ALPHA = 0.60   # Race skill
BETA  = 0.25   # Qualifying
GAMMA = 0.10   # Position change
DELTA = 0.05   # Avg race pace

# ============================================================
# 1. LOAD 2024 SAUDI GP RACE DATA
# ============================================================

print("Loading 2024 Saudi Arabian GP race data...")

session_2024 = fastf1.get_session(2024, "Saudi Arabia", "R")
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
# 4. MODEL TRAINING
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
# 5. MANUAL 2025 SAUDI GP INPUTS
# ============================================================

drivers_2025 = pd.DataFrame({
 "Driver": [
        "VER", "PIA", "RUS", "LEC", "SAI",
        "HAM", "TSU", "GAS", "NOR", "ALB",
        "ALO", "HUL", "OCO", "STR"
    ],
    "Team": [
        "Red Bull Racing", "McLaren", "Mercedes", "Ferrari", "Williams",
        "Ferrari", "Red Bull Racing", "Alpine", "McLaren", "Williams",
        "Aston Martin", "Kick Sauber", "Haas F1 Team", "Aston Martin"
    ],
    "QualiRank": [
        1, 2, 3, 4, 5, 6,
        7, 8, 9, 10, 11, 12, 13, 14
    ]
})

# ============================================================
# 6. MANUAL POSITION CHANGE (2024 SAUDI)
# ============================================================

POSITION_CHANGE_2024_SAUDI = {
    "ALB": 1.0,
    "ALO": -1.0,
    "GAS": -2.0,
    "HAM": -1.0,
    "HUL": 5.0,
    "LEC": -1.0,
    "NOR": -2.0,
    "OCO": 4.0,
    "PIA": 1.0, 
    "RUS": 1.0,
    "STR": -9.0,
    "TSU": -6.0,
    "VER": 0.0,
  
}

# ============================================================
# 7. MANUAL AVG RACE PACE DICTIONARY (PASTE HERE)
# ============================================================
# 🔁 Paste output from avg_race_pace_2024_saudi.py
AVG_RACE_PACE_2024_SAUDI = {
    "ALB": 1.006167,
    "ALO": 0.990152,
    "BEA": 0.990253,
    "BOT": 1.007830,
    "GAS": 1.000000,
    "HAM": 0.989947,
    "HUL": 1.000000,
    "LEC": 0.985332,
    "MAG": 1.006041,
    "NOR": 0.989228,
    "OCO": 1.006452,
    "PER": 0.980337,
    "PIA": 0.989551,
    "RIC": 1.009652,
    "RUS": 0.990094,
    "SAR": 1.007044,
    "STR": 1.011284,
    "TSU": 1.007165,
    "VER": 0.979914,
    "ZHO": 1.003231,
}
# ============================================================
# 8. FILTER DRIVERS
# ============================================================

train_drivers = set(race_skill_2024["Driver"])
drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(train_drivers)
].reset_index(drop=True)

# ============================================================
# 9. PREDICTION
# ============================================================

X_predict = drivers_2025[["Driver", "Team"]]
drivers_2025["PredictedRaceSkill"] = pipeline.predict(X_predict)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(method="average", ascending=True) / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["PositionChange"] = (
    drivers_2025["Driver"]
    .map(POSITION_CHANGE_2024_SAUDI)
    .fillna(0)
)

drivers_2025["PosChangePct"] = (
    1 - (
        drivers_2025["PositionChange"]
        .rank(method="average", ascending=False)
        / len(drivers_2025)
    )
)

drivers_2025["AvgRacePace"] = (
    drivers_2025["Driver"]
    .map(AVG_RACE_PACE_2024_SAUDI)
    .fillna(1.0)
)

drivers_2025["AvgRacePacePct"] = (
    drivers_2025["AvgRacePace"]
    .rank(method="average", ascending=True)
    / len(drivers_2025)
)

# ============================================================
# 10. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    ALPHA * drivers_2025["RaceSkillPct"] +
    BETA  * drivers_2025["QualiPct"] +
    GAMMA * drivers_2025["PosChangePct"] +
    DELTA * drivers_2025["AvgRacePacePct"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 11. OUTPUT
# ============================================================

print("\n🏁 SAUDI GP 2025 – PREDICTED FINISHING ORDER (v1.75)\n")
print(
    drivers_2025[
        [
            "PredictedRank",
            "Driver",
            "Team",
            "QualiRank",
            "RaceSkillPct",
            "AvgRacePacePct",
            "FinalScore"
        ]
    ]
)

# ============================================================
# END
# ============================================================
