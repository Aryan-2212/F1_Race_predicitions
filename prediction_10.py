# ============================================================
# Canadian GP – Race-Level Rank Prediction (Prediction-10)
# Features:
# Qualifying | RaceSkill | Position Change | Recent Form | Reliability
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

# Feature weights (Canada-specific)
W_RACE_SKILL   = 0.35
W_QUALI        = 0.35
W_POS_CHANGE   = 0.15
W_RECENT_FORM  = 0.10
W_RELIABILITY  = 0.05

# ============================================================
# 1. LOAD 2024 CANADIAN GP DATA (RACE SKILL)
# ============================================================

print("Loading 2024 Canadian GP race data...")

session_2024 = fastf1.get_session(2024, "Canada", "R")
session_2024.load(laps=True)

laps = session_2024.laps

clean_laps = (
    laps.pick_quicklaps()
        .loc[laps["LapTime"].notna()]
        .copy()
)

clean_laps["LapTime_s"] = clean_laps["LapTime"].dt.total_seconds()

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
# 2. TRAIN RACE SKILL MODEL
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
# 3. 2025 CANADIAN GP INPUTS (GRID)
# ============================================================

drivers_2025 = pd.DataFrame({
     "Driver": [
        "RUS","VER","PIA","HAM","ALO","NOR","LEC","ALB",
        "HUL","OCO","SAI","STR","TSU","GAS"
    ],
    "Team": [
        "Mercedes","Red Bull Racing","McLaren","Ferrari",
        "Aston Martin","McLaren","Ferrari","Williams",
        "Kick Sauber","Haas F1 Team",
        "Williams","Aston Martin","Red Bull Racing","Alpine"
    ],
    "QualiRank": [
        1,2,3,4,5,6,7,8,9,10,
        11,12,13,14
    ]
})

# ============================================================
# 4. MANUAL FEATURE DICTIONARIES
# ============================================================

# Position change – Canada 2024 (grid → finish)
POSITION_CHANGE_2024_CANADA = {
    "ALB": -7.0,
    "ALO": 0.0,
    "GAS": 6.0,
    "HAM": 3.0,
    "HUL": 6.0,
    "LEC": -8.0,
    "NOR": 1.0,
    "OCO": 8.0,
    "PIA": -1.0,
    "RUS": -2.0,
    "SAI": -4.0,
    "STR": 2.0,
    "TSU": -6.0,
    "VER": 1.0, 
}

# Recent form (last 3 races before Canada – 2025)
RECENT_FORM_2025 = {
    "ALB": 0.5000,
    "ALO": 0.6000,
    "GAS": 0.7000,
    "HAM": 0.2250,
    "HUL": 0.5000,
    "LEC": 0.1500,
    "NOR": 0.0500,
    "OCO": 0.7500,
    "PIA": 0.1000,
    "RUS": 0.3250,
    "SAI": 0.4000,
    "STR": 0.9000,
    "TSU": 0.6500,
    "VER": 0.2250,
}

# Reliability (2024 season)
DRIVER_RELIABILITY_2024 = {
    "ALB": 0.7083, "ALO": 0.9583, "GAS": 0.8333, "HAM": 0.9167,
    "HUL": 0.8750, "LEC": 0.9583, "NOR": 1.0000, "OCO": 0.9167,
    "PIA": 1.0000, "RUS": 0.9167, "SAI": 0.8750, "STR": 0.8333,
    "TSU": 0.8333, "VER": 0.9583
}

# ============================================================
# 5. FILTER & PREDICT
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

drivers_2025["PosChangePct"] = (
    drivers_2025["Driver"]
    .map(POSITION_CHANGE_2024_CANADA)
    .fillna(0)
    .rank(ascending=False) / len(drivers_2025)
)

drivers_2025["RecentForm"] = (
    drivers_2025["Driver"].map(RECENT_FORM_2025).fillna(0.5)
)

drivers_2025["Reliability"] = (
    drivers_2025["Driver"].map(DRIVER_RELIABILITY_2024).fillna(0.9)
)

# ============================================================
# 6. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    W_RACE_SKILL  * drivers_2025["RaceSkillPct"] +
    W_QUALI       * drivers_2025["QualiPct"] +
    W_POS_CHANGE  * drivers_2025["PosChangePct"] +
    W_RECENT_FORM * drivers_2025["RecentForm"] +
    W_RELIABILITY * drivers_2025["Reliability"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 7. OUTPUT
# ============================================================

print("\n🏁 CANADIAN GP 2025 – PREDICTED FINISHING ORDER (Prediction-10)\n")
print(
    drivers_2025[
        ["PredictedRank","Driver","Team","QualiRank",
         "RaceSkillPct","FinalScore"]
    ]
)

# ============================================================
# END
# ============================================================
