# ============================================================
# Crop Yield Prediction - Data Analysis & Charts
# ============================================================
# This file reads the dataset and creates charts.
# Charts are used in your project report and LinkedIn post.
#
# Run this file AFTER train_model.py:
#   python eda.py
# ============================================================

# Import tools
import pandas as pd
import matplotlib
matplotlib.use('Agg')           # needed to save charts without a display window
import matplotlib.pyplot as plt
import pickle
import numpy as np
import os

os.makedirs("static/charts", exist_ok=True)

print("Loading datasets...")

# Load CSV files
df       = pd.read_csv("dataset/yield_df.csv").drop(columns=["Unnamed: 0"], errors="ignore")

print(f"Main dataset : {df.shape[0]} rows, {df.shape[1]} columns")

# Color palette (shades of green - agriculture theme)
COLORS = ["#1b5e20","#2e7d32","#388e3c","#43a047","#4caf50",
          "#66bb6a","#81c784","#a5d6a7","#c8e6c9","#e8f5e9"]

# ============================================================
# Chart 1: Average Yield by Crop Type
# Which crop gives the most yield on average?
# ============================================================
print("\nCreating Chart 1: Yield by Crop...")

fig, ax = plt.subplots(figsize=(10, 5))
crop_avg = df.groupby("Item")["hg/ha_yield"].mean().sort_values(ascending=True) / 10000

bars = ax.barh(crop_avg.index, crop_avg.values, color=COLORS[:len(crop_avg)])
ax.set_xlabel("Average Yield (tonnes/ha)", fontsize=11)
ax.set_title("Average Crop Yield by Crop Type", fontsize=13, fontweight="bold")

for bar, val in zip(bars, crop_avg.values):
    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
            f"{val:.1f}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("static/charts/chart1_crop_type.png", dpi=120)
plt.close()
print("  Saved: chart1_crop_type.png")

# ============================================================
# Chart 2: Yield Trend Over Years (1990-2013)
# Did crop yield improve over time?
# ============================================================
print("Creating Chart 2: Yield Trend...")

fig, ax = plt.subplots(figsize=(10, 5))
year_avg = df.groupby("Year")["hg/ha_yield"].mean() / 10000

ax.plot(year_avg.index, year_avg.values, color="#2e7d32", linewidth=2.5, marker="o", markersize=5)
ax.fill_between(year_avg.index, year_avg.values, alpha=0.15, color="#2e7d32")
ax.set_xlabel("Year", fontsize=11)
ax.set_ylabel("Average Yield (tonnes/ha)", fontsize=11)
ax.set_title("Global Average Crop Yield Over Time (1990–2013)", fontsize=13, fontweight="bold")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("static/charts/chart2_yield_trend.png", dpi=120)
plt.close()
print("  Saved: chart2_yield_trend.png")

# ============================================================
# Chart 3: Yield vs Rainfall
# Does more rain = more yield?
# ============================================================
print("Creating Chart 3: Yield vs Rainfall...")

fig, ax = plt.subplots(figsize=(8, 5))
sample = df.sample(2000, random_state=42)  # plot 2000 random points

ax.scatter(sample["average_rain_fall_mm_per_year"],
           sample["hg/ha_yield"] / 10000,
           alpha=0.4, color="#388e3c", s=20)
ax.set_xlabel("Annual Rainfall (mm/year)", fontsize=11)
ax.set_ylabel("Crop Yield (tonnes/ha)", fontsize=11)
ax.set_title("Does More Rainfall Mean More Yield?", fontsize=13, fontweight="bold")
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("static/charts/chart3_rainfall.png", dpi=120)
plt.close()
print("  Saved: chart3_rainfall.png")

# ============================================================
# Chart 4: Yield vs Temperature
# Does temperature affect yield?
# ============================================================
print("Creating Chart 4: Yield vs Temperature...")

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(sample["avg_temp"],
           sample["hg/ha_yield"] / 10000,
           alpha=0.4, color="#1b5e20", s=20)
ax.set_xlabel("Average Temperature (°C)", fontsize=11)
ax.set_ylabel("Crop Yield (tonnes/ha)", fontsize=11)
ax.set_title("Does Temperature Affect Crop Yield?", fontsize=13, fontweight="bold")
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("static/charts/chart4_temperature.png", dpi=120)
plt.close()
print("  Saved: chart4_temperature.png")

# ============================================================
# Chart 5: Top 10 Countries by Average Yield
# Which countries produce the most?
# ============================================================
print("Creating Chart 5: Top Countries...")

fig, ax = plt.subplots(figsize=(10, 5))
top10 = df.groupby("Area")["hg/ha_yield"].mean().nlargest(10).sort_values()

ax.barh(top10.index, top10.values / 10000, color=COLORS)
ax.set_xlabel("Average Yield (tonnes/ha)", fontsize=11)
ax.set_title("Top 10 Countries by Average Crop Yield", fontsize=13, fontweight="bold")
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("static/charts/chart5_top_countries.png", dpi=120)
plt.close()
print("  Saved: chart5_top_countries.png")

# ============================================================
# Chart 6: Feature Importance
# Which input matters most for prediction?
# ============================================================
print("Creating Chart 6: Feature Importance...")

with open("model/model.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
feature_names  = ["Country", "Crop Type", "Rainfall", "Pesticides", "Temperature"]
importances    = model.feature_importances_
sorted_idx     = np.argsort(importances)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(
    [feature_names[i] for i in sorted_idx],
    [importances[i] * 100 for i in sorted_idx],
    color=COLORS[:len(feature_names)]
)
ax.set_xlabel("Importance (%)", fontsize=11)
ax.set_title("Which Factor Matters Most for Yield Prediction?", fontsize=13, fontweight="bold")

for bar, val in zip(bars, [importances[i]*100 for i in sorted_idx]):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
            f"{val:.1f}%", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("static/charts/chart6_importance.png", dpi=120)
plt.close()
print("  Saved: chart6_importance.png")

print("\nAll 6 charts saved to static/charts/")
print("Use these images in your project report!")
