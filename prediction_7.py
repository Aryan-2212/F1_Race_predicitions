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

# Imola-specific weights (frozen)
ALPHA = 0.50   # Race skill (most important)
BETA  = 0.40   # Qualifying / Grid position
GAMMA = 0.10   # Reliability

# ============================================================
# 1. DRIVER RELIABILITY (2024 – VERIFIED)
# ============================================================

DRIVER_RELIABILITY_2024 = {
    "ALB": 0.7083, "ALO": 0.9583, "GAS": 0.8333, "HAM": 0.9167,
    "HUL": 0.8750, "LEC": 0.9583, "NOR": 1.0000, "OCO": 0.9167,
    "PIA": 1.0000, "RUS": 0.9167, "SAI": 0.8750, "STR": 0.8333,
    "TSU": 0.8333, "VER": 0.9583
}

# ============================================================
# 2. LOAD 2024 EMILIA-ROMAGNA GP RACE DATA
# ============================================================

print("Loading 2024 Emilia-Romagna GP race data...")

session_2024 = fastf1.get_session(2024, "Emilia Romagna", "R")
session_2024.load(laps=True)

laps = (
    session_2024.laps
    .pick_quicklaps()
    .loc[session_2024.laps["LapTime"].notna()]
    .copy()
)

laps["LapTime_s"] = laps["LapTime"].dt.total_seconds()

# ============================================================
# 3. RACE SKILL (RELATIVE LAP PERFORMANCE – FULL RACE)
# ============================================================

laps["LapPerf"] = (
    laps["LapTime_s"] /
    laps.groupby("LapNumber")["LapTime_s"].transform("median")
)

race_skill_2024 = (
    laps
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

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["Driver", "Team"])
])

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
# 5. 2025 IMOLA STARTING GRID (PROVIDED)
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "PIA","VER","RUS","NOR","ALO","SAI","ALB","STR",
        "GAS","LEC","HAM","HUL","OCO","TSU"
    ],
    "Team": [
        "McLaren","Red Bull Racing","Mercedes","McLaren","Aston Martin",
        "Williams","Williams","Aston Martin","Alpine",
        "Ferrari","Ferrari","Kick Sauber","Haas F1 Team","Red Bull Racing"
    ],
    "QualiRank": [1,2,3,4,5,6,7,8,9,10,11,12,13,14]
})

# ============================================================
# 6. FILTER (KEEP ONLY DRIVERS SEEN IN 2024 DATA)
# ============================================================

drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(race_skill_2024["Driver"])
].reset_index(drop=True)

# ============================================================
# 7. PREDICTION
# ============================================================

drivers_2025["PredictedRaceSkill"] = pipeline.predict(
    drivers_2025[["Driver","Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(method="average", ascending=True) / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["Reliability"] = (
    drivers_2025["Driver"]
    .map(DRIVER_RELIABILITY_2024)
    .fillna(0.85)   # rookies / missing data
)

# ============================================================
# 8. FINAL SCORE (PREDICTION-6)
# ============================================================

drivers_2025["FinalScore"] = (
    ALPHA * drivers_2025["RaceSkillPct"] +
    BETA  * drivers_2025["QualiPct"] +
    GAMMA * (1 - drivers_2025["Reliability"])
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 9. OUTPUT
# ============================================================

print("\n🏁 EMILIA-ROMAGNA GP 2025 – PREDICTED FINISHING ORDER (Prediction-6)\n")
print(
    drivers_2025[
        [
            "PredictedRank",
            "Driver",
            "Team",
            "QualiRank",
            "RaceSkillPct",
            "Reliability",
            "FinalScore"
        ]
    ]
)

# ============================================================
# END
# ============================================================
