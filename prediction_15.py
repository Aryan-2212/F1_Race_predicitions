# ============================================================
# ZANDVOORT GP 2025 – RACE PREDICTION (Prediction-14)
# ============================================================

import fastf1
import pandas as pd
import numpy as np

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ============================================================
# 0. CONFIG
# ============================================================

fastf1.Cache.enable_cache("f1_cache")

QUALI_W  = 0.40
RACE_W   = 0.30
FORM_W   = 0.20
RELY_W   = 0.10

RANDOM_STATE = 42

# ============================================================
# 1. LOAD 2024 ZANDVOORT RACE (TRAIN RACE SKILL)
# ============================================================

print("Loading 2024 Dutch GP race data...")

session_2024 = fastf1.get_session(2024, "Netherlands", "R")
session_2024.load(laps=True)

laps = session_2024.laps

clean_laps = (
    laps.pick_quicklaps()
        .loc[laps["LapTime"].notna()]
        .copy()
)

clean_laps["LapTime_s"] = clean_laps["LapTime"].dt.total_seconds()

# ------------------------------------------------------------
# Relative lap performance (race skill)
# ------------------------------------------------------------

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
# 2. TRAIN MODEL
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
    ("prep", preprocessor),
    ("model", model)
])

print("Training RaceSkill model...")
pipeline.fit(X_train, y_train)

# ============================================================
# 3. MANUAL 2025 ZANDVOORT INPUTS (NON-ROOKIES ONLY)
# ============================================================

drivers_2025 = pd.DataFrame({
    "Driver": [
        "PIA","NOR","VER","RUS","LEC","HAM",
        "SAI","ALO","TSU","GAS","ALB","HUL",
        "OCO","STR"
    ],
    "Team": [
        "McLaren","McLaren","Red Bull Racing","Mercedes","Ferrari","Ferrari",
        "Williams","Aston Martin","Red Bull Racing","Alpine","Williams","Kick Sauber",
        "Haas F1 Team","Aston Martin"
    ],
    "QualiRank": [
        1,2,3,4,5,6,
        7,8,9,10,11,12,13,14
    ]
})

# ============================================================
# 4. RELIABILITY (2024 – VERIFIED)
# ============================================================

DRIVER_RELIABILITY_2024 = {
    "ALB": 0.7083, "ALO": 0.9583, "GAS": 0.8333, "HAM": 0.9167,
    "HUL": 0.8750, "LEC": 0.9583, "NOR": 1.0000, "OCO": 0.9167,
    "PIA": 1.0000, "RUS": 0.9167, "SAI": 0.8750, "STR": 0.8333,
    "TSU": 0.8333, "VER": 0.9583
}

# ============================================================
# 5. RECENT FORM (GBR–BEL–HUN)
# ============================================================

RECENT_FORM_2025 = {
    "ALB": 0.4500,
    "ALO": 0.5000,
    "GAS": 0.6250,
    "HAM": 0.3000,
    "HUL": 0.3750,
    "LEC": 0.2500,
    "NOR": 0.0500,
    "OCO": 0.8250,
    "PIA": 0.1000,
    "RUS": 0.1750,
    "SAI": 0.8250,
    "STR": 0.3750,
    "TSU": 0.9000,
    "VER": 0.1750,

}

# ============================================================
# 6. FILTER TO TRAINED DRIVERS
# ============================================================

train_drivers = set(race_skill_2024["Driver"])
drivers_2025 = drivers_2025[
    drivers_2025["Driver"].isin(train_drivers)
].reset_index(drop=True)

# ============================================================
# 7. PREDICTION PIPELINE
# ============================================================

drivers_2025["RaceSkill"] = pipeline.predict(
    drivers_2025[["Driver","Team"]]
)

drivers_2025["RaceSkillPct"] = (
    drivers_2025["RaceSkill"]
    .rank(method="average") / len(drivers_2025)
)

drivers_2025["QualiPct"] = (
    drivers_2025["QualiRank"] /
    drivers_2025["QualiRank"].max()
)

drivers_2025["RecentForm"] = drivers_2025["Driver"].map(RECENT_FORM_2025)
drivers_2025["Reliability"] = drivers_2025["Driver"].map(DRIVER_RELIABILITY_2024)

# ============================================================
# 8. FINAL SCORE
# ============================================================

drivers_2025["FinalScore"] = (
    QUALI_W * drivers_2025["QualiPct"] +
    RACE_W  * drivers_2025["RaceSkillPct"] +
    FORM_W  * drivers_2025["RecentForm"] +
    RELY_W  * (1 - drivers_2025["Reliability"])
)

drivers_2025 = drivers_2025.sort_values("FinalScore").reset_index(drop=True)
drivers_2025["PredictedRank"] = np.arange(1, len(drivers_2025)+1)

# ============================================================
# 9. OUTPUT
# ============================================================

print("\n🏁 ZANDVOORT GP 2025 – PREDICTED FINISHING ORDER (Prediction-14)\n")
print(
    drivers_2025[
        ["PredictedRank","Driver","Team","QualiRank",
         "RaceSkillPct","RecentForm","Reliability","FinalScore"]
    ]
)

# ============================================================
# END
# ============================================================
