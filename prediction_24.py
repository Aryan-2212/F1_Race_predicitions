# ============================================================
# Abu Dhabi GP 2025 – Race Prediction (Prediction-23)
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
W_RACEPACE    = 0.25
W_QUALI       = 0.25
W_RECENTFORM  = 0.15
W_RELIABILITY = 0.05

# ============================================================
# 1. LOAD 2024 ABU DHABI RACE DATA (RaceSkill)
# ============================================================

print("Loading 2024 Abu Dhabi GP race data...")

session_2024 = fastf1.get_session(2024, "Abu Dhabi", "R")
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
    .rename(columns={"LapPerf": "RaceSkill"})
)

# ============================================================
# 2. TRAIN RACESKILL MODEL
# ============================================================

X_train = race_skill_2024[["Driver", "Team"]]
y_train = race_skill_2024["RaceSkill"]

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

print("Training RaceSkill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 3. 2025 ABU DHABI GRID (MANUAL INPUT)
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "VER","NOR","PIA","RUS","LEC","ALO",
        "OCO","TSU","SAI","STR","HAM","ALB","HUL","GAS"
    ],
    "Team": [
        "Red Bull Racing","McLaren","McLaren","Mercedes","Ferrari","Aston Martin",
        "Haas F1 Team","Red Bull Racing","Williams","Aston Martin",
        "Ferrari","Williams","Kick Sauber","Alpine"
    ],
    "QualiRank": [
        1,2,3,4,5,6,
        7,8,9,10,11,12,13,14
    ]
})

# ============================================================
# 4. AVG RACE PACE – 2024 ABU DHABI (PASTE FROM SCRIPT)
# ============================================================

AVG_RACE_PACE_2024_ABU_DHABI = {
    "ALB": 1.003591,
    "ALO": 1.000000,
    "GAS": 0.999543,
    "HAM": 0.999376,
    "HUL": 1.000981,
    "LEC": 0.987655,
    "NOR": 0.985492,
    "OCO": 1.000000,
    "PIA": 0.996972,
    "RUS": 0.989016,
    "SAI": 0.985832,
    "STR": 1.002303,
    "TSU": 1.001779,
    "VER": 0.990053,

}

# ============================================================
# 5. RECENT FORM (BRA–LV–QAT)
# ============================================================

RECENT_FORM_2025 = {
    "ALB": 0.7250,
    "ALO": 0.4750,
    "GAS": 0.8250,
    "HAM": 0.7250,
    "HUL": 0.6250,
    "LEC": 0.4000,
    "NOR": 0.2500,
    "OCO": 0.6250,
    "PIA": 0.3000,
    "RUS": 0.1500,
    "SAI": 0.2000,
    "STR": 1.0000,
    "TSU": 0.8250,
    "VER": 0.0500,
}

# ============================================================
# 6. RELIABILITY (SEASON-LONG)
# ============================================================

DRIVER_RELIABILITY_2025 = {
    "VER":0.96,"NOR":1.00,"PIA":1.00,"LEC":0.96,"RUS":0.92,
    "HAM":0.92,"SAI":0.88,"ALO":0.96,"TSU":0.83,"GAS":0.83,
    "OCO":0.92,"HUL":0.88,"ALB":0.71,"STR":0.83
}

# ============================================================
# 7. FEATURE ENGINEERING
# ============================================================

drivers_2025["RaceSkillPred"] = pipeline.predict(
    drivers_2025[["Driver","Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["RaceSkillPred"]
    .rank(method="average") / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["AvgRacePace"] = drivers_2025["Driver"].map(
    AVG_RACE_PACE_2024_ABU_DHABI
).fillna(1.02)

drivers_2025["AvgRacePacePct"] = (
    drivers_2025["AvgRacePace"]
    .rank(method="average") / len(drivers_2025)
)

drivers_2025["RecentForm"] = drivers_2025["Driver"].map(
    RECENT_FORM_2025
).fillna(0.5)

drivers_2025["Reliability"] = drivers_2025["Driver"].map(
    DRIVER_RELIABILITY_2025
).fillna(0.85)

# ============================================================
# 8. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    W_RACESKILL   * drivers_2025["RaceSkillPct"] +
    W_RACEPACE    * drivers_2025["AvgRacePacePct"] +
    W_QUALI       * drivers_2025["QualiPct"] +
    W_RECENTFORM  * drivers_2025["RecentForm"] +
    W_RELIABILITY * (1 - drivers_2025["Reliability"])
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 9. OUTPUT
# ============================================================

print("\n🏁 ABU DHABI GP 2025 – PREDICTED FINISHING ORDER (Prediction-23)\n")
print(
    drivers_2025[
        ["PredictedRank","Driver","Team","QualiRank","FinalScore"]
    ]
)
