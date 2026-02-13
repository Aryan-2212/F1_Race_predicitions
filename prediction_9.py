# ============================================================
# SPANISH GP 2025 – Race-Level Rank Prediction (Prediction-9)
# Circuit Type: Balanced / Representative
# No new features added (model validation race)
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

# Balanced circuit weights (Spain)
W_QUALI     = 0.35
W_RACESKILL = 0.40
W_RECENT    = 0.15
W_RELIAB    = 0.10

# ============================================================
# 1. LOAD 2024 SPANISH GP RACE DATA
# ============================================================

print("Loading 2024 Spanish GP race data...")

session_2024 = fastf1.get_session(2024, "Spain", "R")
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
# 2. RACE SKILL (RELATIVE LAP PERFORMANCE)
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
    ("prep", preprocessor),
    ("model", model)
])

print("Training race-skill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 4. MANUAL 2025 SPANISH GP INPUTS (STARTING GRID)
# ============================================================
# 🔁 Replace QualiRank with actual 2025 Spain starting grid

drivers_2025 = pd.DataFrame({
"Driver": [
        "PIA","NOR","VER","RUS","HAM","LEC","GAS","ALO",
        "ALB","STR","HUL","OCO","SAI","TSU"
    ],
    "Team": [
        "McLaren","McLaren","Red Bull Racing","Mercedes","Ferrari",
        "Ferrari","Alpine","Aston Martin",
        "Williams","Aston Martin","Kick Sauber","Haas F1 Team","Williams","Red Bull Racing"
    ],
    "QualiRank": [
        1,2,3,4,5,6,7,8,9,10,
        11,12,13,14
    ]
})

# ============================================================
# 5. MANUAL FEATURE DICTIONARIES (VERIFIED)
# ============================================================

DRIVER_RELIABILITY_2024 = {
    "ALB":0.7083,"ALO":0.9583,"GAS":0.8333,"HAM":0.9167,
    "HUL":0.8750,"LEC":0.9583,"NOR":1.0000,"OCO":0.9167,
    "PIA":1.0000,"RUS":0.9167,"SAI":0.8750,"STR":0.8333,
    "TSU":0.8333,"VER":0.9583
}

RECENT_FORM_2025 = {
    "ALB": 0.2857,
    "ALO": 0.7619,
    "GAS": 0.8333,
    "HAM": 0.2381,
    "HUL": 0.6190,
    "LEC": 0.1905,
    "NOR": 0.0476,
    "OCO": 0.5476,
    "PIA": 0.0952,
    "RUS": 0.3333,
    "SAI": 0.4286,
    "STR": 0.8333,
    "TSU": 0.4762,
    "VER": 0.1429,
}
# ============================================================
# 6. PREDICTION
# ============================================================

X_pred = drivers_2025[["Driver", "Team"]]
drivers_2025["RaceSkill"] = pipeline.predict(X_pred)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["RaceSkill"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["Reliability"] = (
    drivers_2025["Driver"].map(DRIVER_RELIABILITY_2024).fillna(0.90)
)

drivers_2025["RecentForm"] = (
    drivers_2025["Driver"].map(RECENT_FORM_2025).fillna(0.50)
)

# ============================================================
# 7. FINAL SCORE (BALANCED CIRCUIT)
# ============================================================

drivers_2025["FinalScore"] = (
    W_RACESKILL * drivers_2025["RaceSkillPct"] +
    W_QUALI     * drivers_2025["QualiPct"] +
    W_RECENT    * drivers_2025["RecentForm"] +
    W_RELIAB    * (1 - drivers_2025["Reliability"])
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 8. OUTPUT
# ============================================================

print("\n🏁 SPANISH GP 2025 – PREDICTED FINISHING ORDER (Prediction-9)\n")
print(
    drivers_2025[
        [
            "PredictedRank",
            "Driver",
            "Team",
            "QualiRank",
            "RaceSkillPct",
            "Reliability",
            "RecentForm",
            "FinalScore"
        ]
    ]
)

# ============================================================
# END
# ============================================================
