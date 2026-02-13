# ============================================================
# MONZA GP 2025 – Grid-Dominant Prediction (Prediction-15.1)
# ============================================================

import fastf1
import pandas as pd
import numpy as np

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

fastf1.Cache.enable_cache("f1_cache")

RANDOM_STATE = 42

# =========================
# MONZA-OPTIMIZED WEIGHTS
# =========================
W_QUALI = 0.45
W_PACE  = 0.20
W_SKILL = 0.15
W_FORM  = 0.10
W_RELY  = 0.10

# ============================================================
# 1. LOAD 2024 MONZA RACE DATA
# ============================================================

print("Loading 2024 Italian GP (Monza) race data...")

session = fastf1.get_session(2024, "Italy", "R")
session.load(laps=True)

laps = session.laps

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
# 3. MODEL TRAINING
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
    ("prep", preprocessor),
    ("model", model)
])

pipeline.fit(X_train, y_train)

# ============================================================
# 4. 2025 MONZA INPUTS (GRID)
# ============================================================

drivers_2025 = pd.DataFrame({
     "Driver": ["VER", "NOR", "PIA", "LEC", "RUS", "ALO", "TSU",
               "HAM", "HUL", "SAI", "ALB", "OCO", "STR", "GAS"],
    "Team": [
        "Red Bull Racing","McLaren","McLaren","Ferrari","Mercedes","Aston Martin",
        "Red Bull Racing","Ferrari","Kick Sauber","Williams","Williams","Haas F1 Team",
        "Aston Martin","Alpine"
    ],
    "QualiRank": [1,2,3,4,5,6,7,8,9,10,11,12,13,14]
})

# ============================================================
# 5. AUXILIARY FEATURES
# ============================================================

RECENT_FORM = {
    "ALB": 0.2750,
    "ALO": 0.4750,
    "GAS": 0.9500,
    "HAM": 0.7000,
    "HUL": 0.7000,
    "LEC": 0.2750,
    "NOR": 0.2000,
    "OCO": 0.8000,
    "PIA": 0.0500,
    "RUS": 0.1000,
    "SAI": 0.9000,
    "STR": 0.3750,
    "TSU": 0.7000,
    "VER": 0.1500,

}

RELIABILITY = {
    "NOR":1.0,"PIA":1.0,"LEC":0.96,"VER":0.96,"RUS":0.92,"HAM":0.92,
    "ALB":0.71,"SAI":0.88,"GAS":0.83,"OCO":0.92,"HUL":0.88,
    "TSU":0.83,"STR":0.83,"ALO":0.96
}

AVG_RACE_PACE_2024_MONZA = {
    "ALB": 1.001950,
    "ALO": 0.999865,
    "GAS": 1.003775,
    "HAM": 0.985429,
    "HUL": 1.003504,
    "LEC": 0.986130,
    "NOR": 0.984657,
    "OCO": 1.013105,
    "PIA": 0.983208,
    "RUS": 0.992773,
    "SAI": 0.988603,
    "STR": 1.000135,
    "TSU": 1.018117,
    "VER": 0.984993,
}

# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

drivers_2025["RaceSkill"] = pipeline.predict(
    drivers_2025[["Driver","Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["RaceSkill"].rank() / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["RecentForm"] = drivers_2025["Driver"].map(RECENT_FORM)
drivers_2025["Reliability"] = drivers_2025["Driver"].map(RELIABILITY)
drivers_2025["AvgRacePace"] = drivers_2025["Driver"].map(AVG_RACE_PACE_2024_MONZA)
drivers_2025["AvgRacePacePct"] = (
    drivers_2025["AvgRacePace"].rank() / len(drivers_2025)
)

# ============================================================
# 7. FINAL SCORE (MONZA-OPTIMIZED)
# ============================================================

drivers_2025["FinalScore"] = (
    W_QUALI * drivers_2025["QualiPct"] +
    W_PACE  * drivers_2025["AvgRacePacePct"] +
    W_SKILL * drivers_2025["RaceSkillPct"] +
    W_FORM  * drivers_2025["RecentForm"] +
    W_RELY  * drivers_2025["Reliability"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 8. OUTPUT
# ============================================================

print("\n🏁 MONZA GP 2025 – PREDICTED FINISHING ORDER (Prediction-15.1)\n")
print(
    drivers_2025[
        ["PredictedRank","Driver","Team","QualiRank","FinalScore"]
    ]
)
