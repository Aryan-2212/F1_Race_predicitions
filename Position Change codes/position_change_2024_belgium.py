# ============================================================
# Compute Average Position Change – 2024 British GP
# Output: Python dictionary
# ============================================================

import fastf1
import pandas as pd

fastf1.Cache.enable_cache("f1_cache")

print("Loading 2024 Belgian GP race results...")

# Load 2024 Belgian GP race session
session = fastf1.get_session(2024, "Belgian Grand Prix", "R")
session.load()

results = session.results.copy()

# Keep only rows with valid grid & finish positions
pos_change = results.loc[
    results["GridPosition"].notna() & results["Position"].notna(),
    ["Abbreviation", "GridPosition", "Position"]
].copy()

# Position gain (+) or loss (-)
pos_change["PositionChange"] = (
    pos_change["GridPosition"] - pos_change["Position"]
)

# Average per driver (single race, but future-proof)
pos_change_dict = (
    pos_change
    .groupby("Abbreviation")["PositionChange"]
    .mean()
    .to_dict()
)

print("\nAverage Position Change (2024 Belgian GP):\n")
for k, v in pos_change_dict.items():
    print(f"{k}: {v:+.1f}")

# ------------------------------------------------------------
# OPTIONAL: Save to file for reuse
# ------------------------------------------------------------

with open("position_change_2024_Belgium.pydata", "w") as f:
    f.write("POSITION_CHANGE_2024_BELGIUM = {\n")
    for k, v in pos_change_dict.items():
        f.write(f'    "{k}": {v},\n')
    f.write("}\n")

print("\nSaved dictionary to position_change_2024_Belgium.pydata")
