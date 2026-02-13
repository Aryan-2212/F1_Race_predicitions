import pandas as pd
import matplotlib.pyplot as plt


# OR REFER TO THE COLAB FILE LINK ATTACHED
# https://colab.research.google.com/drive/1LgjaPnBHSIPCE2ZUyLBQ1qua58nEBAWG?usp=sharing

# Load results
df = pd.read_csv("f1_2025_predictions.csv")

# Add absolute error
df["abs_error"] = abs(df["predicted_rank"] - df["actual_rank"])

# =========================
# Graph 1: Predicted vs Actual Rank (Scatter)
# =========================
plt.figure()
plt.scatter(df["predicted_rank"], df["actual_rank"])
plt.xlabel("Predicted Rank")
plt.ylabel("Actual Rank")
plt.title("Predicted Rank vs Actual Rank (All Races)")
plt.grid(True)
plt.show()

# =========================
# Graph 2: Absolute Rank Deviation per Driver
# =========================
driver_error = df.groupby("driver")["abs_error"].mean().sort_values()

plt.figure()
driver_error.plot(kind="bar")
plt.xlabel("Driver")
plt.ylabel("Mean Absolute Rank Deviation")
plt.title("Average Absolute Rank Deviation per Driver")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y")
plt.show()

# =========================
# Graph 3: Race-wise Mean Rank Error
# =========================
race_error = df.groupby("race")["abs_error"].mean()

plt.figure()
race_error.plot(kind="bar")
plt.xlabel("Race")
plt.ylabel("Mean Absolute Rank Error")
plt.title("Race-wise Mean Rank Error")
plt.xticks(rotation=90)
plt.grid(axis="y")
plt.show()

# =========================
# Graph 4: Podium Overlap
# =========================
podium_overlap = []

for race, sub in df.groupby("race"):
    pred_top3 = set(sub.sort_values("predicted_rank").head(3)["driver"])
    act_top3 = set(sub.sort_values("actual_rank").head(3)["driver"])
    overlap = len(pred_top3 & act_top3)
    podium_overlap.append((race, overlap))

podium_df = pd.DataFrame(podium_overlap, columns=["race", "overlap"])

plt.figure()
plt.bar(podium_df["race"], podium_df["overlap"])
plt.xlabel("Race")
plt.ylabel("Podium Overlap (0–3)")
plt.title("Predicted vs Actual Podium Overlap")
plt.xticks(rotation=90)
plt.grid(axis="y")
plt.show()

# =========================
# Graph 5: Example Race – Belgium GP
# =========================
belgium = df[df["race"].str.contains("BELGIUM", case=False)]

plt.figure()
plt.bar(belgium["driver"], belgium["predicted_rank"])
plt.bar(belgium["driver"], belgium["actual_rank"])
plt.xlabel("Driver")
plt.ylabel("Rank")
plt.title("Belgian GP 2025 – Predicted vs Actual Ranking")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y")
plt.show()


