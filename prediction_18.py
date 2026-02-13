# ============================================================
# SINGAPORE GP 2025 – RACE OUTCOME PREDICTION (Prediction-17)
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

W_RACESKILL   = 0.30
W_RACEPACE    = 0.20
W_QUALI       = 0.20
W_RELIABILITY = 0.20
W_DNF         = 0.10

# ============================================================
# 1. LOAD 2024 SINGAPORE GP DATA (RaceSkill)
# ============================================================

print("Loading 2024 Singapore GP race data...")

session_2024 = fastf1.get_session(2024, "Singapore", "R")
session_2024.load(laps=True)

laps = session_2024.laps

clean_laps = (
    laps
    .pick_quicklaps()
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

print("Training race skill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 3. 2025 SINGAPORE GP INPUTS (NO ROOKIES)
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "RUS","VER","PIA","NOR","HAM","LEC","ALO","HUL","TSU",
        "STR","OCO","SAI","GAS","ALB"
    ],
    "Team": [
        "Mercedes","Red Bull Racing","McLaren","McLaren","Ferrari","Ferrari",
        "Aston Martin","Kick Sauber","Red Bull Racing","Aston Martin","Haas F1 Team",
        "Williams","Alpine","Williams`"
    ],
    "QualiRank": [
        1,2,3,4,5,6,7,8,9,10,11,12,13,14
    ]
})

drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(race_skill_2024["Driver"])
].reset_index(drop=True)

# ============================================================
# 4. MANUAL FEATURE DICTIONARIES
# ============================================================

# 🔁 PASTE FROM avg_race_pace_2024_singapore.py
AVG_RACE_PACE_2024_SINGAPORE = {
   "ALB": 1.006057,
    "ALO": 0.998528,
    "BOT": 1.010095,
    "COL": 1.000697,
    "GAS": 1.006614,
    "HAM": 0.996167,
    "HUL": 0.998569,
    "LEC": 0.998933,
    "MAG": 1.005890,
    "NOR": 0.981201,
    "OCO": 1.004851,
    "PER": 0.999303,
    "PIA": 0.994546,
    "RIC": 1.002434,
    "RUS": 0.994789,
    "SAI": 0.997332,
    "STR": 1.006098,
    "TSU": 1.002541,
    "VER": 0.983916,
    "ZHO": 1.009604,
}

DRIVER_RELIABILITY_2024 = {
    "VER":0.9583,"NOR":1.0,"PIA":1.0,"LEC":0.9583,"HAM":0.9167,"RUS":0.9167,
    "ALO":0.9583,"STR":0.8333,"TSU":0.8333,"ALB":0.7083,"SAI":0.8750,
    "HUL":0.8750,"OCO":0.9167,"GAS":0.8333
}

DNF_RISK_SINGAPORE = {
    "VER":0.05,"NOR":0.05,"PIA":0.05,"LEC":0.05,"HAM":0.10,"RUS":0.10,
    "ALO":0.10,"STR":0.15,"TSU":0.15,"ALB":0.20,"SAI":0.10,
    "HUL":0.15,"OCO":0.10,"GAS":0.15
}

# ============================================================
# 5. PREDICTIONS
# ============================================================

drivers_2025["PredRaceSkill"] = pipeline.predict(
    drivers_2025[["Driver","Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredRaceSkill"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["AvgRacePace"] = drivers_2025["Driver"].map(
    AVG_RACE_PACE_2024_SINGAPORE
).fillna(1.0)

drivers_2025["AvgRacePacePct"] = (
    drivers_2025["AvgRacePace"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["Reliability"] = drivers_2025["Driver"].map(
    DRIVER_RELIABILITY_2024
)

drivers_2025["DNFRisk"] = drivers_2025["Driver"].map(
    DNF_RISK_SINGAPORE
)

# ============================================================
# 6. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    W_RACESKILL   * drivers_2025["RaceSkillPct"] +
    W_RACEPACE    * drivers_2025["AvgRacePacePct"] +
    W_QUALI       * drivers_2025["QualiPct"] +
    W_RELIABILITY * (1 - drivers_2025["Reliability"]) +
    W_DNF         * drivers_2025["DNFRisk"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025)+1)

# ============================================================
# 7. OUTPUT
# ============================================================

print("\n🏁 SINGAPORE GP 2025 – PREDICTED FINISHING ORDER (Prediction-17)\n")
print(
    drivers_2025[
        ["PredictedRank","Driver","Team","QualiRank","FinalScore"]
    ]
)

# ============================================================
# END
# ============================================================
