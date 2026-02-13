# ============================================================
# QATAR GP 2025 – RACE PREDICTION (Prediction-22)
# ============================================================

import fastf1
import pandas as pd
import numpy as np

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ============================================================
# CONFIG
# ============================================================

fastf1.Cache.enable_cache("f1_cache")
RANDOM_STATE = 42

W_RACESKILL   = 0.30
W_RACEPACE    = 0.25
W_QUALI       = 0.20
W_RECENTFORM  = 0.15
W_RELIABILITY = 0.10

# ============================================================
# 1. LOAD 2024 QATAR GP RACE DATA (for RaceSkill)
# ============================================================

print("Loading 2024 Qatar GP race data...")

session_2024 = fastf1.get_session(2024, "Qatar", "R")
session_2024.load(laps=True)

laps = session_2024.laps

# ============================================================
# 2. CLEAN LAPS
# ============================================================

clean_laps = (
    laps
    .pick_quicklaps()
    .loc[laps["LapTime"].notna()]
    .copy()
)

clean_laps["LapTime_s"] = clean_laps["LapTime"].dt.total_seconds()

# ============================================================
# 3. RACESKILL (RELATIVE LAP PERFORMANCE)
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
# 4. TRAIN RACESKILL MODEL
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

print("Training race-skill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 5. 2025 QATAR GP INPUTS (GRID)
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "PIA","NOR","VER","RUS","SAI","ALO",
        "GAS","LEC","HUL","ALB","TSU","OCO",
        "HAM","STR"
    ],
    "Team": [
        "McLaren","McLaren","Red Bull Racing","Mercedes","Williams","Aston Martin",
        "Alpine","Ferrari","Kick Sauber","Williams","Red Bull Racing",
        "Haas F1 Team","Ferrari","Aston Martin"
    ],
    "QualiRank": [
        1,2,3,4,5,6,
        7,8,9,10,11,12,13,14
    ]
})

# ============================================================
# 6. AVG RACE PACE (2024 QATAR) – PASTE YOUR DICT HERE
# ============================================================

AVG_RACE_PACE_2024_QATAR = {
    "ALB": 1.011299,
    "ALO": 1.000686,
    "GAS": 0.995304,
    "HAM": 1.000000,
    "HUL": 1.013961,
    "LEC": 0.987754,
    "NOR": 0.987347,
    "OCO": 1.000000,
    "PIA": 0.988230,
    "RUS": 0.996780,
    "SAI": 0.990817,
    "STR": 1.000000,
    "TSU": 1.012775,
    "VER": 0.985458,
}

# ============================================================
# 7. RECENT FORM (BRA–USA–MEX / )
# ============================================================

RECENT_FORM_2025 = {
    "ALB": 0.8000,
    "ALO": 0.6000,
    "GAS": 0.8500,
    "HAM": 0.4500,
    "HUL": 0.2500,
    "LEC": 0.3500,
    "NOR": 0.2000,
    "OCO": 0.6750,
    "PIA": 0.4500,
    "RUS": 0.1000,
    "SAI": 0.7500,
    "STR": 0.9000,
    "TSU": 0.6750,
    "VER": 0.0500,
}

# ============================================================
# 8. RELIABILITY (SEASON-LEVEL)
# ============================================================

DRIVER_RELIABILITY_2025 = {
   "VER": 0.96, "NOR": 1.00, "PIA": 1.00, "LEC": 0.96, "HAM": 0.92,
    "RUS": 0.92, "SAI": 0.88, "ALB": 0.71, "ALO": 0.96, "STR": 0.83,
    "TSU": 0.83, "GAS": 0.83, "OCO": 0.92, "HUL": 0.88
}

# ============================================================
# 9. FILTER TRAINED DRIVERS
# ============================================================

train_drivers = set(race_skill_2024["Driver"])
drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(train_drivers)
].reset_index(drop=True)

# ============================================================
# 10. PREDICTION
# ============================================================

drivers_2025["PredictedRaceSkill"] = pipeline.predict(
    drivers_2025[["Driver", "Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["AvgRacePace"] = (
    drivers_2025["Driver"]
    .map(AVG_RACE_PACE_2024_QATAR)
    .fillna(1.0)
)

drivers_2025["AvgRacePacePct"] = (
    drivers_2025["AvgRacePace"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] /
    drivers_2025["QualiRank"].max()
)

drivers_2025["RecentForm"] = (
    drivers_2025["Driver"]
    .map(RECENT_FORM_2025)
    .fillna(0.5)
)

drivers_2025["Reliability"] = (
    drivers_2025["Driver"]
    .map(DRIVER_RELIABILITY_2025)
    .fillna(0.9)
)

# ============================================================
# 11. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    W_RACESKILL   * drivers_2025["RaceSkillPct"] +
    W_RACEPACE    * drivers_2025["AvgRacePacePct"] +
    W_QUALI       * drivers_2025["QualiPct"] +
    W_RECENTFORM  * drivers_2025["RecentForm"] +
    W_RELIABILITY * drivers_2025["Reliability"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 12. OUTPUT
# ============================================================

print("\n🏁 QATAR GP 2025 – PREDICTED FINISHING ORDER (Prediction-22)\n")
print(
    drivers_2025[
        [
            "PredictedRank",
            "Driver",
            "Team",
            "QualiRank",
            "FinalScore"
        ]
    ]
)

# ============================================================
# END
# ============================================================
