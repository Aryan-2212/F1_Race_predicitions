# ============================================================
# AZERBAIJAN GP 2025 – Race Outcome Prediction (Prediction-16)
# Track type: Street + Long Straights (DNF-aware)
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

# Feature Weights
W_PACE   = 0.25
W_SKILL  = 0.20
W_QUALI  = 0.20
W_RELIAB = 0.20
W_DNF    = 0.15

# ============================================================
# 1. LOAD 2024 AZERBAIJAN GP (TRAIN RACE SKILL)
# ============================================================

print("Loading 2024 Azerbaijan GP race data...")

session_2024 = fastf1.get_session(2024, "Azerbaijan", "R")
session_2024.load(laps=True)

laps = session_2024.laps

# ============================================================
# 2. CLEAN RACING LAPS
# ============================================================

clean_laps = (
    laps
    .pick_quicklaps()
    .loc[laps["LapTime"].notna()]
    .copy()
)

clean_laps["LapTime_s"] = clean_laps["LapTime"].dt.total_seconds()

# ============================================================
# 3. RACE SKILL (RELATIVE LAP PERFORMANCE)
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
# 4. TRAIN MODEL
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

pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", model)
])

print("Training race skill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 5. 2025 BAKU STARTING GRID (MANUAL INPUT)
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "VER", "SAI", "RUS", "TSU", "NOR", "PIA",
        "LEC", "ALO", "HAM", "STR", "HUL", "GAS",
        "ALB", "OCO"
    ],
    "Team": [
        "Red Bull Racing", "Williams", "Mercedes", "Red Bull Racing","McLaren","McLaren",
        "Ferrari", "Aston Martin", "Ferrari", "Aston Martin", "Kick Sauber", "Alpine","Williams", "Haas F1 Team"
    ],
    "QualiRank": [
        1, 2, 3, 4, 5, 6,
        7, 8, 9, 10, 11, 12, 13, 14
    ]
})

# ============================================================
# 6. AVG RACE PACE – 2024 AZERBAIJAN (PASTE OUTPUT)
# ============================================================

AVG_RACE_PACE_2024_AZERBAIJAN = {
    "ALB": 1.001819,
    "ALO": 1.000649,
    "BEA": 0.997502,
    "BOT": 1.005751,
    "COL": 1.001594,
    "GAS": 1.006040,
    "HAM": 0.996167,
    "HUL": 0.997089,
    "LEC": 0.990157,
    "NOR": 0.999351,
    "OCO": 1.009839,
    "PER": 0.989867,
    "PIA": 0.989358,
    "RIC": 1.004177,
    "RUS": 0.993373,
    "SAI": 0.990166,
    "STR": 1.004049,
    "TSU": 1.019822,
    "VER": 0.994433,
    "ZHO": 1.010068,
}

# ============================================================
# 7. DRIVER RELIABILITY (2024 SEASON – VERIFIED)
# ============================================================

DRIVER_RELIABILITY_2024 = {
    "VER": 0.9583, "NOR": 1.0000, "PIA": 1.0000, "LEC": 0.9583,
    "RUS": 0.9167, "HAM": 0.9167, "ALO": 0.9583, "TSU": 0.8333,
    "SAI": 0.8750, "ALB": 0.7083, "HUL": 0.8750, "STR": 0.8333,
    "OCO": 0.9167, "GAS": 0.8333
}

# ============================================================
# 8. DNF RISK (INVERTED RELIABILITY)
# ============================================================

DNF_RISK = {d: 1 - r for d, r in DRIVER_RELIABILITY_2024.items()}

# ============================================================
# 9. PREDICTION
# ============================================================

X_pred = drivers_2025[["Driver", "Team"]]
drivers_2025["PredictedRaceSkill"] = pipeline.predict(X_pred)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["AvgRacePace"] = (
    drivers_2025["Driver"]
    .map(AVG_RACE_PACE_2024_AZERBAIJAN)
    .fillna(1.0)
)

drivers_2025["AvgRacePacePct"] = (
    drivers_2025["AvgRacePace"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["Reliability"] = (
    drivers_2025["Driver"]
    .map(DRIVER_RELIABILITY_2024)
    .fillna(0.90)
)

drivers_2025["DNFRisk"] = (
    drivers_2025["Driver"]
    .map(DNF_RISK)
    .fillna(0.10)
)

# ============================================================
# 10. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    W_PACE  * drivers_2025["AvgRacePacePct"] +
    W_SKILL * drivers_2025["RaceSkillPct"] +
    W_QUALI * drivers_2025["QualiPct"] +
    W_RELIAB * (1 - drivers_2025["Reliability"]) +
    W_DNF   * drivers_2025["DNFRisk"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 11. OUTPUT
# ============================================================

print("\n🏁 AZERBAIJAN GP 2025 – PREDICTED FINISHING ORDER (Prediction-16)\n")
print(
    drivers_2025[
        [
            "PredictedRank", "Driver", "Team", "QualiRank",
            "RaceSkillPct", "AvgRacePacePct", "Reliability",
            "DNFRisk", "FinalScore"
        ]
    ]
)

# ============================================================
# END
# ============================================================
