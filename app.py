# ============================================================
# Crop Yield Prediction - Web Application
# ============================================================
# This file runs the website where users can enter crop
# details and get a yield prediction from our ML model.
#
# How to run:
#   1. First run train_model.py  (only once)
#   2. Then run this file: python app.py
#   3. Open browser at: http://127.0.0.1:5000
# ============================================================

# Step 1: Import tools
from flask import Flask, render_template, request  # Flask = web framework
import pickle                                       # to load our saved model
import numpy as np                                 # for number arrays

# Step 2: Create the web app
app = Flask(__name__)

# Step 3: Load the trained model from the saved file
# This runs once when the app starts
with open("model/model.pkl", "rb") as f:
    saved_data = pickle.load(f)

model   = saved_data["model"]    # the trained ML model
le_area = saved_data["le_area"]  # country name encoder
le_item = saved_data["le_item"]  # crop name encoder
AREAS   = sorted(saved_data["areas"])  # sorted list of countries
ITEMS   = sorted(saved_data["items"])  # sorted list of crops

print(f"Model loaded! {len(AREAS)} countries, {len(ITEMS)} crops available.")

# ============================================================
# Step 4: Define the web pages (called "routes")
# ============================================================

# HOME PAGE - shows the prediction form
@app.route("/")
def home():
    # Send the list of countries and crops to the HTML page
    return render_template("index.html", areas=AREAS, items=ITEMS)


# PREDICTION PAGE - runs when user clicks "Predict" button
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get values that the user typed in the form
        area      = request.form["area"]        # country name (text)
        item      = request.form["item"]        # crop name (text)
        rainfall  = float(request.form["rainfall"])    # rainfall in mm
        pesticide = float(request.form["pesticides"])  # pesticides in tonnes
        avg_temp  = float(request.form["avg_temp"])    # temperature in °C

        # Convert country and crop names to numbers (model needs numbers)
        area_enc = le_area.transform([area])[0]
        item_enc = le_item.transform([item])[0]

        # Put all inputs into an array for the model
        input_data = np.array([[area_enc, item_enc, rainfall, pesticide, avg_temp]])

        # Ask the model to predict the yield
        prediction_hg = model.predict(input_data)[0]

        # Convert from hg/ha to tonnes/ha (divide by 10000)
        # hg = hectogram, ha = hectare
        prediction_tonnes = round(prediction_hg / 10000, 2)
        prediction_hg     = round(prediction_hg, 0)

        # Send results back to the HTML page to display
        return render_template(
            "index.html",
            areas=AREAS,
            items=ITEMS,
            prediction=prediction_hg,
            tonnes=prediction_tonnes,
            selected_area=area,
            selected_item=item,
            selected_rainfall=rainfall,
            selected_pesticide=pesticide,
            selected_temp=avg_temp,
        )

    except Exception as e:
        # If something goes wrong, show an error message
        return render_template(
            "index.html",
            areas=AREAS,
            items=ITEMS,
            error=f"Something went wrong: {str(e)}"
        )


# Step 5: Start the web server
if __name__ == "__main__":
    print("Starting web server...")
    print("Open your browser and go to: http://127.0.0.1:5000")
    app.run(debug=True)
