# ============================================================
# SILVERSTONE GP 2025 – Race-Level Rank Prediction (Prediction-12)
# Feature added: Relative Avg Race Pace (DICT-BASED, Saudi-style)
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

# ---- Final weights (wet/intermediate context) ----
W_QUALI = 0.30
W_RACESKILL = 0.25
W_AVGPACE = 0.15
W_RELIABILITY = 0.20
W_POSCHANGE = 0.05
W_RECENT = 0.05

# ============================================================
# 1. LOAD 2024 SILVERSTONE RACE DATA
# ============================================================

print("Loading 2024 British GP race data...")

session_2024 = fastf1.get_session(2024, "Silverstone", "R")
session_2024.load(laps=True)

laps = (
    session_2024.laps
    .pick_quicklaps()
    .loc[session_2024.laps["LapTime"].notna()]
    .copy()
)

laps["LapTime_s"] = laps["LapTime"].dt.total_seconds()

# ============================================================
# 2. RACE SKILL (RELATIVE LAP PERFORMANCE)
# ============================================================

laps["LapPerf"] = (
    laps["LapTime_s"] /
    laps.groupby("LapNumber")["LapTime_s"].transform("median")
)

race_skill_2024 = (
    laps.groupby(["Driver", "Team"])["LapPerf"]
    .median()
    .reset_index()
    .rename(columns={"LapPerf": "RaceSkillScore"})
)

# ============================================================
# 3. TRAIN RACE SKILL MODEL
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
    ("prep", preprocessor),
    ("model", model)
])

print("Training race-skill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 4. MANUAL 2025 SILVERSTONE INPUTS (NON-ROOKIES)
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "VER","PIA","NOR","RUS","HAM","LEC",
        "ALO","GAS","SAI","TSU","ALB","OCO","STR","HUL"
    ],
    "Team": [
        "Red Bull Racing","McLaren","McLaren","Mercedes","Ferrari","Ferrari",
        "Aston Martin","Alpine","Williams","Red Bull Racing","Williams",
        "Haas F1 Team","Aston Martin","Kick Sauber"
    ],
    "QualiRank": [1,2,3,4,5,6,7,8,9,10,11,12,13,14]
})

# ============================================================
# 5. MANUAL FEATURE DICTIONARIES
# ============================================================


AVG_RACE_PACE_2024_SILVERSTONE = {
    "ALB": 1.002233,
    "ALO": 1.000000,
    "GAS": 1.000000,
    "HAM": 0.989460,
    "HUL": 0.999638,
    "LEC": 0.996225,
    "NOR": 0.989520,
    "OCO": 1.008668,
    "PIA": 0.991364,
    "RUS": 0.990953,
    "SAI": 0.996134,
    "STR": 0.998626,
    "TSU": 1.001611,
    "VER": 0.992143,
}

DRIVER_RELIABILITY_2024 = {
    "ALB":0.7083,"ALO":0.9583,"GAS":0.8333,"HAM":0.9167,
    "HUL":0.8750,"LEC":0.9583,"NOR":1.0000,"OCO":0.9167,
    "PIA":1.0000,"RUS":0.9167,"SAI":0.8750,"STR":0.8333,
    "TSU":0.8333,"VER":0.9583
}

RECENT_FORM_2025 = {
    "ALB": 1.0000,
    "ALO": 0.3500,
    "GAS": 0.6250,
    "HAM": 0.2000,
    "HUL": 0.3000,
    "LEC": 0.1500,
    "NOR": 0.2500,
    "OCO": 0.5250,
    "PIA": 0.0500,
    "RUS": 0.1000,
    "SAI": 0.9000,
    "STR": 0.9500,
    "TSU": 0.8000,
    "VER": 0.4000,
}

POSITION_CHANGE_2024_SILVERSTONE = {
    "ALB": 0.0,
    "ALO": 2.0,
    "GAS": -1.0,
    "HAM": 1.0,
    "HUL": 0.0,
    "LEC": -3.0,
    "NOR": 0.0,
    "OCO": 2.0,
    "PIA": 1.0,
    "RUS": -18.0,
    "SAI": 2.0,
    "STR": 1.0,
    "TSU": 3.0,
    "VER": 2.0,
}

# ============================================================
# 6. FEATURE ENGINEERING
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
    drivers_2025["Driver"]
    .map(AVG_RACE_PACE_2024_SILVERSTONE)
    .fillna(1.0)
)

drivers_2025["AvgRacePacePct"] = (
    drivers_2025["AvgRacePace"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["Reliability"] = (
    drivers_2025["Driver"].map(DRIVER_RELIABILITY_2024).fillna(0.90)
)

drivers_2025["RecentForm"] = (
    drivers_2025["Driver"].map(RECENT_FORM_2025).fillna(0.50)
)

drivers_2025["PosChange"] = (
    drivers_2025["Driver"]
    .map(POSITION_CHANGE_2024_SILVERSTONE)
    .fillna(0)
)

drivers_2025["PosChangePct"] = (
    1 - drivers_2025["PosChange"].rank(ascending=False) / len(drivers_2025)
)

# ============================================================
# 7. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    W_QUALI * drivers_2025["QualiPct"] +
    W_RACESKILL * drivers_2025["RaceSkillPct"] +
    W_AVGPACE * drivers_2025["AvgRacePacePct"] +
    W_RELIABILITY * drivers_2025["Reliability"] +
    W_POSCHANGE * drivers_2025["PosChangePct"] +
    W_RECENT * drivers_2025["RecentForm"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 8. OUTPUT
# ============================================================

print("\n🏁 SILVERSTONE GP 2025 – PREDICTED FINISHING ORDER (Prediction-12)\n")
print(
    drivers_2025[
        [
            "PredictedRank",
            "Driver",
            "Team",
            "QualiRank",
            "RaceSkillPct",
            "AvgRacePacePct",
            "Reliability",
            "FinalScore"
        ]
    ]
)

# ============================================================
# END
# ============================================================
