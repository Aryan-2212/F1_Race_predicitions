# ============================================================
# LAS VEGAS GP 2025 – Race Finish Prediction (Prediction-21)
# Features: Quali, AvgRacePace, RaceSkill, Reliability, DNF Risk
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

W_QUALI       = 0.30
W_RACEPACE    = 0.30
W_RACESKILL   = 0.20
W_RELIABILITY = 0.10
W_DNF         = 0.10

# ============================================================
# 1. LOAD 2024 LAS VEGAS GP (TRAINING)
# ============================================================

print("Loading 2024 Las Vegas GP race data...")

session_2024 = fastf1.get_session(2024, "Las Vegas", "R")
session_2024.load(laps=True)

laps = session_2024.laps

clean_laps = (
    laps.pick_quicklaps()
        .loc[laps["LapTime"].notna()]
        .copy()
)

clean_laps["LapTime_s"] = clean_laps["LapTime"].dt.total_seconds()

# ============================================================
# 2. RACE SKILL (RELATIVE LAP PERFORMANCE)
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
# 3. MODEL TRAINING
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

pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", model)
])

print("Training race skill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 4. MANUAL 2025 LAS VEGAS GRID INPUT
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "NOR","VER","SAI","RUS","PIA","ALO",
        "LEC","GAS","HUL","STR","OCO",
        "ALB","HAM","TSU"
    ],
    "Team": [
        "McLaren","Red Bull Racing","Williams","Mercedes","McLaren","Aston Martin",
        "Ferrari","Alpine","Kick Sauber","Aston Martin","Haas F1 Team",
        "Williams","Ferrari","Red Bull Racing"
    ],
    "QualiRank": [
        1,2,3,4,5,6,
        7,8,9,10,11,12,
        13,14
    ]
})

# ============================================================
# 5. AVG RACE PACE – 2024 LAS VEGAS (PASTE YOUR DICT HERE)
# ============================================================

AVG_RACE_PACE_2024_VEGAS = {
     "ALB": 1.007574,
    "ALO": 1.000036,
    "GAS": 1.011053,
    "HAM": 0.988231,
    "HUL": 1.000483,
    "LEC": 0.989211,
    "NOR": 0.997618,
    "OCO": 1.007604,
    "PIA": 0.996937,
    "RUS": 0.991746,
    "SAI": 0.990709,
    "STR": 1.001488,
    "TSU": 1.000051,
    "VER": 0.992325,
}

# ============================================================
# 6. RELIABILITY & DNF RISK (2024-BASED)
# ============================================================

DRIVER_RELIABILITY = {
    "VER": 0.96, "NOR": 1.00, "PIA": 1.00, "LEC": 0.96, "HAM": 0.92,
    "RUS": 0.92, "SAI": 0.88, "ALB": 0.71, "ALO": 0.96, "STR": 0.83,
    "TSU": 0.83, "GAS": 0.83, "OCO": 0.92, "HUL": 0.88
}

DNF_RISK = {
    "VER": 0.05, "NOR": 0.05, "PIA": 0.05, "LEC": 0.05, "HAM": 0.10,
    "RUS": 0.10, "SAI": 0.15, "ALB": 0.30, "ALO": 0.10, "STR": 0.20,
    "TSU": 0.20, "GAS": 0.20, "OCO": 0.10, "HUL": 0.15
}

# ============================================================
# 7. FEATURE ENGINEERING
# ============================================================

drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(race_skill_2024["Driver"])
].reset_index(drop=True)

drivers_2025["PredictedRaceSkill"] = pipeline.predict(
    drivers_2025[["Driver","Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["AvgRacePace"] = (
    drivers_2025["Driver"].map(AVG_RACE_PACE_2024_VEGAS).fillna(1.0)
)

drivers_2025["AvgRacePacePct"] = (
    drivers_2025["AvgRacePace"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["Reliability"] = (
    drivers_2025["Driver"].map(DRIVER_RELIABILITY).fillna(0.85)
)

drivers_2025["DNFRisk"] = (
    drivers_2025["Driver"].map(DNF_RISK).fillna(0.15)
)

# ============================================================
# 8. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    W_QUALI       * drivers_2025["QualiPct"] +
    W_RACEPACE    * drivers_2025["AvgRacePacePct"] +
    W_RACESKILL   * drivers_2025["RaceSkillPct"] +
    W_RELIABILITY * (1 - drivers_2025["Reliability"]) +
    W_DNF         * drivers_2025["DNFRisk"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 9. OUTPUT
# ============================================================

print("\n🏁 LAS VEGAS GP 2025 – PREDICTED FINISHING ORDER (Prediction-21)\n")
print(
    drivers_2025[
        ["PredictedRank","Driver","Team","QualiRank","FinalScore"]
    ]
)

# ============================================================
# END
# ============================================================
