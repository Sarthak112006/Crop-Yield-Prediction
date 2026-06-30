# ============================================================
# Crop Yield Prediction - Train the Machine Learning Model
# ============================================================
# This file teaches the computer to predict crop yield
# by learning patterns from historical agricultural data.
# Run this file FIRST before running app.py
# ============================================================

# Step 1: Import the tools we need
import pandas as pd                          # for reading CSV files
import numpy as np                           # for numbers and math
import pickle                                # for saving the trained model
import os                                    # for creating folders

from sklearn.ensemble import RandomForestRegressor   # our ML algorithm
from sklearn.model_selection import train_test_split # to split data
from sklearn.preprocessing import LabelEncoder       # to convert text to numbers
from sklearn.metrics import r2_score, mean_absolute_error  # to check accuracy

print("Starting model training...")
print("-" * 40)

# ============================================================
# Step 2: Load the dataset
# ============================================================
# yield_df.csv is the main file - it already has rainfall,
# pesticides and temperature merged together for us

df = pd.read_csv("dataset/yield_df.csv")

# Remove an unnecessary column that came with the file
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

print(f"Dataset loaded! Total rows: {len(df)}")
print(f"Columns: {list(df.columns)}")

# ============================================================
# Step 3: Convert text columns into numbers
# ============================================================
# ML models only understand numbers, not words like "India" or "Wheat"
# LabelEncoder converts: Albania=0, Algeria=1, Angola=2 ... etc

le_area = LabelEncoder()   # encoder for country names
le_item = LabelEncoder()   # encoder for crop names

df["Area_enc"] = le_area.fit_transform(df["Area"])  # encode countries
df["Item_enc"] = le_item.fit_transform(df["Item"])  # encode crops

print(f"\nCountries in dataset : {df['Area'].nunique()}")
print(f"Crops in dataset     : {df['Item'].nunique()}")
print(f"Crops: {list(df['Item'].unique())}")

# ============================================================
# Step 4: Choose input features and the output (target)
# ============================================================
# Features = what we give to the model as input
# Target   = what we want the model to predict

feature_columns = [
    "Area_enc",                       # which country
    "Item_enc",                       # which crop
    "average_rain_fall_mm_per_year",  # how much rain
    "pesticides_tonnes",              # how many pesticides used
    "avg_temp",                       # average temperature
]

X = df[feature_columns]    # inputs  (features)
y = df["hg/ha_yield"]      # output  (crop yield in hg/ha)

print(f"\nInput features : {feature_columns}")
print(f"Output target  : hg/ha_yield (hectograms per hectare)")

# ============================================================
# Step 5: Split data into training and testing sets
# ============================================================
# We train the model on 80% of data
# We test how accurate it is on the remaining 20%
# This is like studying from a textbook and then taking an exam

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing
    random_state=42     # fixes randomness so results are same every run
)

print(f"\nTraining rows : {len(X_train)}")
print(f"Testing rows  : {len(X_test)}")

# ============================================================
# Step 6: Train the model
# ============================================================
# Random Forest = many decision trees working together
# n_estimators=100 means 100 trees in the forest
# It takes 1-2 minutes, please wait...

print("\nTraining the model... please wait...")

model = RandomForestRegressor(
    n_estimators=100,   # number of trees
    random_state=42     # for consistent results
)
model.fit(X_train, y_train)   # THIS is where learning happens

print("Training complete!")

# ============================================================
# Step 7: Check accuracy
# ============================================================
predictions = model.predict(X_test)

r2  = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print(f"\nModel Accuracy:")
print(f"  R² Score : {r2:.4f}  (1.0 = perfect, 0 = useless)")
print(f"  MAE      : {mae:.2f} hg/ha average error")
print(f"  In simple terms: the model is {r2*100:.1f}% accurate!")

# ============================================================
# Step 8: Save the trained model to a file
# ============================================================
# We save everything needed for predictions later:
# - the trained model
# - the encoders (to convert country/crop names to numbers)
# - the list of valid countries and crops

os.makedirs("model", exist_ok=True)

save_data = {
    "model"  : model,
    "le_area": le_area,
    "le_item": le_item,
    "areas"  : list(le_area.classes_),   # list of all country names
    "items"  : list(le_item.classes_),   # list of all crop names
}

with open("model/model.pkl", "wb") as f:
    pickle.dump(save_data, f)

print("\nModel saved to model/model.pkl")
print("-" * 40)
print("Done! Now run: python app.py")
