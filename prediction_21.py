# ============================================================
# BRAZIL GP 2025 – Race Finish Prediction (Prediction-20)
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

W_RACESKILL   = 0.30
W_RACEPACE    = 0.25
W_QUALI       = 0.20
W_RECENTFORM  = 0.15
W_RELIABILITY = 0.10

RANDOM_STATE = 42

# ============================================================
# LOAD 2024 BRAZIL GP DATA (RACESKILL)
# ============================================================

print("Loading 2024 Brazilian GP race data...")

session_2024 = fastf1.get_session(2024, "Brazil", "R")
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
# TRAIN RACE SKILL MODEL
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

print("Training race skill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 2025 BRAZIL GP INPUTS
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "NOR","LEC","PIA","RUS","GAS","HUL",
        "ALO","ALB","HAM","STR","SAI","TSU","VER","OCO"
    ],
    "Team": [
        "McLaren","Ferrari","McLaren","Mercedes","Alpine","Kick Sauber","Aston Martin",
        "Williams","Ferrari","Aston Martin","Williams","Red Bull Racing","Red Bull Racing","Haas F1 Team"
    ],
    "QualiRank": [
        1,2,3,4,5,6,7,8,9,10,11,12,13,14
    ]
})

# ============================================================
# AVG RACE PACE – 2024 BRAZIL 
# ============================================================

AVG_RACE_PACE_2024_BRAZIL = {
    "ALB": 1.000000,
    "ALO": 0.997746,
    "GAS": 0.993415,
    "HAM": 0.999953,
    "HUL": 1.005885,
    "LEC": 0.998398,
    "NOR": 0.996512,
    "OCO": 0.999312,
    "PIA": 1.000047,
    "RUS": 0.995823,
    "SAI": 1.012114,
    "STR": 1.000000,
    "TSU": 1.001376,
    "VER": 0.992608,
}

# ============================================================
# RELIABILITY (SEASON-LONG)
# ============================================================

DRIVER_RELIABILITY = {
    "VER":0.9583,"NOR":1.0000,"PIA":1.0000,"RUS":0.9167,
    "HAM":0.9167,"LEC":0.9583,"ALO":0.9583,"SAI":0.8750,
    "TSU":0.8333,"OCO":0.9167,"ALB":0.7083,"STR":0.8333,
    "HUL":0.8750,"GAS":0.8333
}

# ============================================================
# RECENT FORM (AUT–GBR–BEL)
# ============================================================

RECENT_FORM_2025 = {
    "ALB": 0.6250,
    "ALO": 0.5000,
    "GAS": 1.0000,
    "HAM": 0.3000,
    "HUL": 0.8750,
    "LEC": 0.1500,
    "NOR": 0.0750,
    "OCO": 0.7000,
    "PIA": 0.2250,
    "RUS": 0.2250,
    "SAI": 0.8750,
    "STR": 0.5500,
    "TSU": 0.4500,
    "VER": 0.0750,
}

# ============================================================
# FEATURE ENGINEERING
# ============================================================

drivers_2025["PredictedRaceSkill"] = pipeline.predict(
    drivers_2025[["Driver","Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(method="average") / len(drivers_2025)
)

drivers_2025["AvgRacePacePct"] = (
    drivers_2025["Driver"]
    .map(AVG_RACE_PACE_2024_BRAZIL)
    .rank(method="average") / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["RecentForm"] = drivers_2025["Driver"].map(RECENT_FORM_2025)
drivers_2025["Reliability"] = drivers_2025["Driver"].map(DRIVER_RELIABILITY)

# ============================================================
# FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    W_RACESKILL   * drivers_2025["RaceSkillPct"] +
    W_RACEPACE    * drivers_2025["AvgRacePacePct"] +
    W_QUALI       * drivers_2025["QualiPct"] +
    W_RECENTFORM  * drivers_2025["RecentForm"] +
    W_RELIABILITY * (1 - drivers_2025["Reliability"])
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025)+1)

# ============================================================
# OUTPUT
# ============================================================

print("\n🏁 BRAZIL GP 2025 – PREDICTED FINISHING ORDER (Prediction-20)\n")
print(
    drivers_2025[
        ["PredictedRank","Driver","Team","QualiRank","FinalScore"]
    ]
)
