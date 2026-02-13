# ============================================================
# COTA (USA GP) – Race Outcome Prediction (Prediction-18)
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

W_RACESKILL   = 0.20
W_RACEPACE    = 0.20
W_QUALI       = 0.35
W_RECENTFORM  = 0.15
W_RELIABILITY = 0.10

# ============================================================
# 1. LOAD 2024 COTA RACE DATA (for RaceSkill)
# ============================================================

print("Loading 2024 United States GP race data...")

session_2024 = fastf1.get_session(2024, "United States", "R")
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
    clean_laps["LapTime_s"]
    / clean_laps.groupby("LapNumber")["LapTime_s"].transform("median")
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

print("Training RaceSkill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 3. MANUAL 2025 COTA INPUTS
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "VER", "NOR", "LEC", "RUS", "HAM", "PIA",
        "SAI", "ALO", "HUL", "TSU", "GAS", "OCO",
        "ALB", "STR"
    ],
    "Team": [
        "Red Bull Racing", "McLaren", "Ferrari", "Mercedes", "Ferrari", "McLaren",
        "Williams", "Aston Martin", "Kick Sauber", "Red Bull Racing",
        "Alpine", "Haas F1 Team", "Williams", "Aston Martin"
    ],
    "QualiRank": [
        1, 3, 2, 4, 5, 6,
        7, 8, 10, 9, 11, 12, 13, 14
    ]
})

# ============================================================
# 4. AUXILIARY FEATURE DICTIONARIES
# ============================================================

# ---- Avg Race Pace (2024 COTA) ----
AVG_RACE_PACE_2024_COTA = {
    "ALB": 1.008973,
    "ALO": 1.002979,
    "GAS": 1.001741,
    "HAM": 1.000000,
    "HUL": 0.997473,
    "LEC": 0.985178,
    "NOR": 0.989828,
    "OCO": 1.008376,
    "PIA": 0.989619,
    "RUS": 0.993688,
    "SAI": 0.985018,
    "STR": 1.006466,
    "TSU": 1.004019,
    "VER": 0.985899,
}

# ---- Recent Form (rolling window you decided) ----
RECENT_FORM_2025 = {
    "ALB": 0.6250,
    "ALO": 0.7500,
    "GAS": 0.9500,
    "HAM": 0.3000,
    "HUL": 1.0000,
    "LEC": 0.2500,
    "NOR": 0.1500,
    "OCO": 0.8000,
    "PIA": 0.4000,
    "RUS": 0.1000,
    "SAI": 0.3500,
    "STR": 0.8500,
    "TSU": 0.4750,
    "VER": 0.0500,
}

# ---- Reliability (verified season-long values) ----
DRIVER_RELIABILITY_2024 = {
    "VER": 0.9583, "NOR": 1.0000, "PIA": 1.0000, "RUS": 0.9167,
    "HAM": 0.9167, "LEC": 0.9583, "ALO": 0.9583, "SAI": 0.8750,
    "TSU": 0.8333, "OCO": 0.9167, "HUL": 0.8750, "ALB": 0.7083,
    "STR": 0.8333, "GAS": 0.8333
}

# ============================================================
# 5. FILTER VALID DRIVERS
# ============================================================

valid_drivers = set(race_skill_2024["Driver"])
drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(valid_drivers)
].reset_index(drop=True)

# ============================================================
# 6. FEATURE COMPUTATION
# ============================================================

drivers_2025["PredRaceSkill"] = pipeline.predict(
    drivers_2025[["Driver", "Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredRaceSkill"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["AvgRacePace"] = (
    drivers_2025["Driver"]
    .map(AVG_RACE_PACE_2024_COTA)
    .fillna(1.0)
)

drivers_2025["AvgRacePacePct"] = (
    drivers_2025["AvgRacePace"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["RecentForm"] = (
    drivers_2025["Driver"]
    .map(RECENT_FORM_2025)
    .fillna(0.5)
)

drivers_2025["Reliability"] = (
    drivers_2025["Driver"]
    .map(DRIVER_RELIABILITY_2024)
    .fillna(0.85)
)

# ============================================================
# 7. FINAL SCORE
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
# 8. OUTPUT
# ============================================================

print("\n🏁 COTA (USA GP) 2025 – PREDICTED FINISHING ORDER (Prediction-18)\n")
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
