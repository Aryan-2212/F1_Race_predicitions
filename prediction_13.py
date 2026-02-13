# ============================================================
# Belgian GP – Race-Level Rank Prediction (Prediction-13)
# Features:
# Quali + RaceSkill + AvgRacePace + Reliability + PositionChange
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

W_RACE_SKILL = 0.35
W_QUALI      = 0.30
W_RACE_PACE  = 0.15
W_RELIAB     = 0.10
W_POSCHANGE  = 0.10

# ============================================================
# 1. LOAD 2024 BELGIAN GP DATA
# ============================================================

print("Loading 2024 Belgian GP race data...")

session_2024 = fastf1.get_session(2024, "Belgium", "R")
session_2024.load(laps=True)

laps = session_2024.laps

clean_laps = (
    laps
    .pick_quicklaps()
    .loc[laps["LapTime"].notna()]
    .copy()
)

clean_laps["LapTime_s"] = clean_laps["LapTime"].dt.total_seconds()

# ============================================================
# 2. RACE SKILL (LAP-BASED)
# ============================================================

clean_laps["LapPerf"] = (
    clean_laps["LapTime_s"]
    / clean_laps.groupby("LapNumber")["LapTime_s"].transform("median")
)

race_skill_2024 = (
    clean_laps
    .groupby(["Driver", "Team"])["LapPerf"]
    .median()
    .reset_index()
    .rename(columns={"LapPerf": "RaceSkillScore"})
)

# ============================================================
# 3. MODEL TRAINING
# ============================================================

X_train = race_skill_2024[["Driver", "Team"]]
y_train = race_skill_2024["RaceSkillScore"]

preprocessor = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), ["Driver", "Team"])]
)

model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=RANDOM_STATE
)

pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", model)
])

print("Training race-skill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 4. 2025 BELGIUM GRID INPUT (NO ROOKIES)
# ============================================================

drivers_2025 = pd.DataFrame({
   "Driver": [
        "NOR","PIA","LEC","VER","ALB","RUS","TSU",
        "OCO","GAS","HUL","STR","SAI","HAM","ALO"
    ],
    "Team": [
        "McLaren","McLaren","Ferrari","Red Bull Racing","Williams",
        "Mercedes","Red Bull Racing","Haas F1 Team","Alpine",
        "Kick Sauber","Aston Martin","Williams",
        "Ferrari","Aston Martin"
    ],
    "QualiRank": [
        1,2,3,4,5,6,7,8,9,10,11,12,13,14
    ]
})

# ============================================================
# 5. MANUAL FEATURE DICTIONARIES
# ============================================================

# Avg Race Pace – paste from avg_race_pace_2024_belgium.py
AVG_RACE_PACE_2024_BELGIUM = {
    "ALB": 1.000348,
    "ALO": 1.002007,
    "GAS": 1.004169,
    "HAM": 0.989215,
    "HUL": 1.004582,
    "LEC": 0.990745,
    "NOR": 0.990663,
    "OCO": 1.002694,
    "PIA": 0.991057,
    "RUS": 0.989536,
    "SAI": 0.992862,
    "STR": 1.004078,
    "TSU": 1.002575,
    "VER": 0.991364,
}

# Reliability (verified)
DRIVER_RELIABILITY_2024 = {
    "ALB":0.7083,"ALO":0.9583,"GAS":0.8333,"HAM":0.9167,
    "HUL":0.8750,"LEC":0.9583,"NOR":1.0000,"OCO":0.9167,
    "PIA":1.0000,"RUS":0.9167,"SAI":0.8750,"STR":0.8333,
    "TSU":0.8333,"VER":0.9583
}

# Position Change – Belgium 2024 (grid → finish)
POSITION_CHANGE_2024_BELGIUM = {
    "ALB": -2.0,
    "ALO": 0.0,
    "GAS": -1.0,
    "HAM": 2.0,
    "HUL": -2.0,
    "LEC": -2.0,
    "NOR": -1.0,
    "OCO": 0.0,
    "PIA": 3.0,
    "RUS": -14.0,
    "SAI": 1.0,
    "STR": 4.0,
    "TSU": 4.0,
    "VER": 7.0,
}

# ============================================================
# 6. FILTER & PREDICT
# ============================================================

drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(race_skill_2024["Driver"])
].reset_index(drop=True)

drivers_2025["PredRaceSkill"] = pipeline.predict(
    drivers_2025[["Driver","Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredRaceSkill"].rank() / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["AvgRacePacePct"] = (
    drivers_2025["Driver"]
    .map(AVG_RACE_PACE_2024_BELGIUM)
    .fillna(1.0)
    .rank() / len(drivers_2025)
)

drivers_2025["Reliability"] = (
    drivers_2025["Driver"]
    .map(DRIVER_RELIABILITY_2024)
    .fillna(0.85)
)

drivers_2025["PosChangePct"] = (
    drivers_2025["Driver"]
    .map(POSITION_CHANGE_2024_BELGIUM)
    .fillna(0)
    .rank(ascending=False) / len(drivers_2025)
)

# ============================================================
# 7. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    W_RACE_SKILL * drivers_2025["RaceSkillPct"] +
    W_QUALI      * drivers_2025["QualiPct"] +
    W_RACE_PACE  * drivers_2025["AvgRacePacePct"] +
    W_RELIAB     * (1 - drivers_2025["Reliability"]) +
    W_POSCHANGE  * drivers_2025["PosChangePct"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025)+1)

# ============================================================
# 8. OUTPUT
# ============================================================

print("\n🏁 BELGIAN GP 2025 – PREDICTED FINISHING ORDER (Prediction-13)\n")
print(
    drivers_2025[
        ["PredictedRank","Driver","Team","QualiRank","FinalScore"]
    ]
)
