# ============================================================
# 🇲🇽 MEXICO GP 2025 – RACE PREDICTION (Prediction-19)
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

# Feature weights
W_RACESKILL   = 0.30
W_RACEPACE    = 0.25
W_QUALI       = 0.20
W_RECENTFORM  = 0.15
W_RELIABILITY = 0.10

# ============================================================
# 1. LOAD 2024 MEXICO GP RACE DATA
# ============================================================

print("Loading 2024 Mexico GP race data...")
session_2024 = fastf1.get_session(2024, "Mexico City", "R")
session_2024.load(laps=True)

laps = session_2024.laps

# ============================================================
# 2. CLEAN RACE LAPS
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
# 4. TRAIN RACE SKILL MODEL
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
# 5. 2025 MEXICO GP – MANUAL INPUTS
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "NOR", "LEC", "HAM", "RUS", "VER",
        "PIA", "TSU", "OCO", "SAI", "HUL",
        "ALO", "ALB", "GAS", "STR"
    ],
    "Team": [
        "McLaren", "Ferrari", "Ferrari", "Mercedes", "Red Bull Racing", "McLaren",
        "Red Bull Racing", "Haas F1 Team", "Williams", "Kick Sauber","Aston Martin",
        "Williams", "Alpine", "Aston Martin"
    ],
    "QualiRank": [
        1,2,3,4,5,6,7,8,9,10,11,12,13,14
    ]
})

# ============================================================
# 6. AVG RACE PACE – 2024 MEXICO GP (DICT)
# ============================================================

AVG_RACE_PACE_2024_MEXICO = {
    "ALO": 1.012471,
    "GAS": 1.002599,
    "HAM": 0.989641,
    "HUL": 0.997401,
    "LEC": 0.985715,
    "NOR": 0.982367,
    "OCO": 1.011412,
    "PIA": 0.992483,
    "RUS": 0.992824,
    "SAI": 0.985593,
    "STR": 1.005922,
    "VER": 0.991473,
}

# ============================================================
# 7. RELIABILITY – 2024 SEASON
# ============================================================

DRIVER_RELIABILITY_2024 = {
    "VER": 0.9583,
    "NOR": 1.0000,
    "PIA": 1.0000,
    "LEC": 0.9583,
    "HAM": 0.9167,
    "RUS": 0.9167,
    "ALO": 0.9583,
    "SAI": 0.8750,
    "TSU": 0.8333,
    "ALB": 0.7083,
    "GAS": 0.8333,
    "OCO": 0.9167,
    "HUL": 0.8750,
    "STR": 0.8333
}

# ============================================================
# 8. RECENT FORM (AUT–GBR–BEL)
# ============================================================

RECENT_FORM_2025 = {
    "ALB": 0.7000,
    "ALO": 0.5500,
    "GAS": 1.0000,
    "HAM": 0.2500,
    "HUL": 0.8000,
    "LEC": 0.2000,
    "NOR": 0.1500,
    "OCO": 0.9000,
    "PIA": 0.4000,
    "RUS": 0.1000,
    "SAI": 0.6000,
    "STR": 0.7500,
    "TSU": 0.3500,
    "VER": 0.0500,
}

# ============================================================
# 9. FILTER DRIVERS (NO FABRICATION)
# ============================================================

valid_drivers = set(race_skill_2024["Driver"])
drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(valid_drivers)
].reset_index(drop=True)

# ============================================================
# 10. FEATURE ENGINEERING
# ============================================================

drivers_2025["PredictedRaceSkill"] = pipeline.predict(
    drivers_2025[["Driver", "Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["AvgRacePace"] = drivers_2025["Driver"].map(
    AVG_RACE_PACE_2024_MEXICO
)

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

drivers_2025["RecentForm"] = drivers_2025["Driver"].map(
    RECENT_FORM_2025
)

# ============================================================
# 11. FINAL SCORE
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
# 12. OUTPUT
# ============================================================

print("\n🏁 MEXICO GP 2025 – PREDICTED FINISHING ORDER (Prediction-19)\n")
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
