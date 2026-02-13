# ============================================================
# AUSTRIAN GP 2025 – Race-Level Rank Prediction (Prediction-11)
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

# ---- Locked weights ----
W_QUALI = 0.35
W_RACESKILL = 0.30
W_RECENT = 0.15
W_RELIABILITY = 0.10
W_POSCHANGE = 0.10

# ============================================================
# 1. LOAD 2024 AUSTRIAN GP RACE DATA
# ============================================================

print("Loading 2024 Austrian GP race data...")

session_2024 = fastf1.get_session(2024, "Austria", "R")
session_2024.load(laps=True)

laps = session_2024.laps.pick_quicklaps()
laps = laps[laps["LapTime"].notna()].copy()
laps["LapTime_s"] = laps["LapTime"].dt.total_seconds()

# ============================================================
# 2. RACE SKILL (RELATIVE LAP PERFORMANCE)
# ============================================================

laps["LapPerf"] = (
    laps["LapTime_s"] /
    laps.groupby("LapNumber")["LapTime_s"].transform("median")
)

race_skill_2024 = (
    laps.groupby(["Driver", "Team"])["LapPerf"]
    .median()
    .reset_index()
    .rename(columns={"LapPerf": "RaceSkillScore"})
)

# ============================================================
# 3. MODEL TRAINING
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

print("Training race-skill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 4. MANUAL 2025 AUSTRIAN GP INPUTS (NON-ROOKIES ONLY)
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "NOR","LEC","PIA","HAM","RUS","VER","GAS",
        "ALO","ALB","STR","OCO","TSU","SAI","HUL"
    ],
    "Team": [
        "McLaren","Ferrari","McLaren","Ferrari","Mercedes","Red Bull Racing",
        "Alpine","Aston Martin","Williams","Aston Martin","Haas F1 Team",
        "Red Bull Racing","Williams","Kick Sauber"
    ],
    "QualiRank": [
        1, 2, 3, 4, 5, 6,
        7, 8, 9, 10, 11, 12, 13,14
    ]
})
# ============================================================
# 5. POSITION CHANGE – 2024 AUSTRIA (MANUAL)
# ============================================================

POSITION_CHANGE_2024_AUSTRIA = {
    "ALB": 1.0,
    "ALO": -3.0,
    "GAS": 3.0,
    "HAM": 1.0,
    "HUL": 3.0,
    "LEC": -5.0,
    "NOR": -18.0,
    "OCO": -2.0,
    "PIA": 5.0,
    "RUS": 2.0,
    "SAI": 1.0,
    "STR": 4.0,
    "TSU": 0.0,
    "VER": -4.0,
}

# ============================================================
# 6. RELIABILITY (2024 SEASON – VERIFIED)
# ============================================================

DRIVER_RELIABILITY_2024 = {
    "ALB": 0.7083, "ALO": 0.9583, "GAS": 0.8333, "HAM": 0.9167,
    "HUL": 0.8750, "LEC": 0.9583, "NOR": 1.0000, "OCO": 0.9167,
    "PIA": 1.0000, "RUS": 0.9167, "SAI": 0.8750, "STR": 0.8333,
    "TSU": 0.8333, "VER": 0.9583
}

# ============================================================
# 7. RECENT FORM (LAST 3 RACES – 2025)
# ============================================================

RECENT_FORM_2025 = {
    "ALB": 0.9750,
    "ALO": 0.5500,
    "GAS": 0.9000,
    "HAM": 0.2500,
    "HUL": 0.3750,
    "LEC": 0.1000,
    "NOR": 0.3000,
    "OCO": 0.4500,
    "PIA": 0.0500,
    "RUS": 0.1750,
    "SAI": 0.5000,
    "STR": 0.9750,
    "TSU": 0.8500,
    "VER": 0.1750,
}

# ============================================================
# 8. FILTER TO TRAINED DRIVERS ONLY
# ============================================================

drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(race_skill_2024["Driver"])
].reset_index(drop=True)

# ============================================================
# 9. FEATURE ENGINEERING
# ============================================================

drivers_2025["PredictedRaceSkill"] = pipeline.predict(
    drivers_2025[["Driver","Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["PredictedRaceSkill"]
    .rank(ascending=True) / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] / drivers_2025["QualiRank"].max()
)

drivers_2025["Reliability"] = (
    drivers_2025["Driver"].map(DRIVER_RELIABILITY_2024).fillna(0.90)
)

drivers_2025["RecentForm"] = (
    drivers_2025["Driver"].map(RECENT_FORM_2025).fillna(0.50)
)

drivers_2025["PosChange"] = (
    drivers_2025["Driver"].map(POSITION_CHANGE_2024_AUSTRIA).fillna(0)
)

drivers_2025["PosChangePct"] = (
    1 - drivers_2025["PosChange"].rank(ascending=False) / len(drivers_2025)
)

# ============================================================
# 10. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    W_QUALI * drivers_2025["QualiPct"] +
    W_RACESKILL * drivers_2025["RaceSkillPct"] +
    W_RECENT * drivers_2025["RecentForm"] +
    W_RELIABILITY * drivers_2025["Reliability"] +
    W_POSCHANGE * drivers_2025["PosChangePct"]
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025) + 1)

# ============================================================
# 11. OUTPUT
# ============================================================

print("\n🏁 AUSTRIAN GP 2025 – PREDICTED FINISHING ORDER (Prediction-11)\n")
print(
    drivers_2025[
        ["PredictedRank","Driver","Team","QualiRank","RaceSkillPct","FinalScore"]
    ]
)

# ============================================================
# END
# ============================================================
