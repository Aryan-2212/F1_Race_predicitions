# ============================================================
# Hungarian GP 2025 – Race-Level Rank Prediction (Prediction-13)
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
W_QUALI = 0.35
W_RACESKILL = 0.30
W_RECENT = 0.25
W_RELIABILITY = 0.10

# ============================================================
# 1. LOAD 2024 HUNGARIAN GP RACE DATA
# ============================================================

print("Loading 2024 Hungarian GP race data...")

session_2024 = fastf1.get_session(2024, "Hungary", "R")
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
# 4. MODEL TRAINING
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

print("Training race-skill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 5. MANUAL 2025 HUNGARIAN GP INPUTS (GRID POSITIONS)
# ============================================================
# 🔁 Replace QualiRank with actual 2025 Hungary qualifying/grid

drivers_2025 = pd.DataFrame({
    "Driver": [
        "LEC", "PIA", "NOR", "RUS", "ALO", "STR", "VER",
        "HAM", "SAI", "GAS", "OCO", "HUL", "ALB", "TSU"
    ],
    "Team": [
        "Ferrari","McLaren","McLaren","Mercedes","Aston Martin","Aston Martin","Red Bull Racing",
        "Ferrari","Williams","Alpine","Haas F1 Team","Kick Sauber","Williams","Red Bull Racing"
    ],
    "QualiRank": [
        1,2,3,4,5,6,
        7,8,9,10,11,12,13,14
    ]
})

# ============================================================
# 6. RECENT FORM (LAST 3 RACES)
# ============================================================

RECENT_FORM_2025 = {
    "ALB": 0.4500,
    "ALO": 0.5500,
    "GAS": 0.4000,
    "HAM": 0.1500,
    "HUL": 0.3000,
    "LEC": 0.2250,
    "NOR": 0.0500,
    "OCO": 0.7500,
    "PIA": 0.1000,
    "RUS": 0.2250,
    "SAI": 0.9000,
    "STR": 0.6750,
    "TSU": 0.8000,
    "VER": 0.3500,
}

# ============================================================
# 7. RELIABILITY (2024 SEASON)
# ============================================================

DRIVER_RELIABILITY_2024 = {
    "VER": 0.9583,
    "NOR": 1.0000,
    "PIA": 1.0000,
    "RUS": 0.9167,
    "LEC": 0.9583,
    "HAM": 0.9167,
    "ALO": 0.9583,
    "SAI": 0.8750,
    "ALB": 0.7083,
    "TSU": 0.8333,
    "GAS": 0.8333,
    "HUL": 0.8750,
    "OCO": 0.9167,
    "STR": 0.8333
}

# ============================================================
# 8. FILTER DRIVERS (NO ROOKIES)
# ============================================================

train_drivers = set(race_skill_2024["Driver"])
drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(train_drivers)
].reset_index(drop=True)

# ============================================================
# 9. PREDICTION
# ============================================================

X_predict = drivers_2025[["Driver", "Team"]]
drivers_2025["PredictedRaceSkill"] = pipeline.predict(X_predict)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(method="average", ascending=True) / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["RecentForm"] = (
    drivers_2025["Driver"]
    .map(RECENT_FORM_2025)
    .fillna(RECENT_FORM_2025.values().__iter__().__next__())
)

drivers_2025["Reliability"] = (
    drivers_2025["Driver"]
    .map(DRIVER_RELIABILITY_2024)
    .fillna(0.90)
)

# ============================================================
# 10. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    W_QUALI * drivers_2025["QualiPct"] +
    W_RACESKILL * drivers_2025["RaceSkillPct"] +
    W_RECENT * drivers_2025["RecentForm"] +
    W_RELIABILITY * (1 - drivers_2025["Reliability"])
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 11. OUTPUT
# ============================================================

print("\n🏁 HUNGARIAN GP 2025 – PREDICTED FINISHING ORDER (Prediction-13)\n")
print(
    drivers_2025[
        ["PredictedRank","Driver","Team","QualiRank","RaceSkillPct","RecentForm","Reliability","FinalScore"]
    ]
)

# ============================================================
# END
# ============================================================
