# 🌾 Crop Yield Prediction
**StarInfoSec Internship Project**

A machine learning web application that predicts crop yield (in hg/ha) based on country, crop type, rainfall, pesticide usage, and temperature — built using Python, Flask, and Scikit-learn.

---

## 📊 Dataset
The project uses **5 CSV files** from the FAO (Food and Agriculture Organization):

| File | Description |
|------|-------------|
| `yield.csv` | Raw crop yield data (56,717 rows, 101 countries) |
| `yield_df.csv` | Pre-merged dataset with all features (28,242 rows) |
| `pesticides.csv` | Pesticide usage per country per year |
| `rainfall.csv` | Annual average rainfall per country |
| `temp.csv` | Average temperature per country per year |

- **101 countries**, **10 crop types**, **1990–2013**
- **No missing values** in the merged dataset

---

## 🤖 Model Performance

| Model | R² Score | MAE | RMSE |
|-------|----------|-----|------|
| **Random Forest** ✅ | **0.9857** | 3752.48 | 10181.76 |
| Gradient Boosting | 0.8333 | 21805.26 | 34773.82 |

### Feature Importances
| Feature | Importance |
|---------|-----------|
| Crop Type | 60.87% |
| Pesticides | 11.03% |
| Temperature | 10.85% |
| Rainfall | 8.65% |
| Country | 5.50% |
| Year | 3.10% |

---

## 🛠️ Tech Stack
- **Python 3.x**
- **Scikit-learn** — Random Forest Regressor
- **Pandas / NumPy** — data processing
- **Flask** — web framework
- **Matplotlib** — visualizations
- **HTML/CSS** — frontend UI

---

## 📁 Project Structure
```
crop-yield-prediction/
├── dataset/
│   ├── yield.csv
│   ├── yield_df.csv
│   ├── pesticides.csv
│   ├── rainfall.csv
│   └── temp.csv
├── model/
│   └── model.pkl
├── static/
│   └── charts/        ← EDA visualizations
├── templates/
│   └── index.html
├── app.py             ← Flask web app
├── train_model.py     ← ML training script
├── eda.py             ← EDA & charts
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/crop-yield-prediction.git
cd crop-yield-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (generates model/model.pkl)
python train_model.py

# 4. (Optional) Generate EDA charts
python eda.py

# 5. Start the web application
python app.py
```

Open your browser at **http://127.0.0.1:5000**

---

## 🌱 Crop Types Supported
Maize, Potatoes, Rice (paddy), Sorghum, Soybeans, Wheat, Cassava, Sweet Potatoes, Plantains, Yams

---

## 📸 Screenshots
*(Add screenshots of the web app here)*

---

## 📝 Conclusion
This project demonstrates how machine learning can be applied to agricultural data to predict crop yields with **98.57% accuracy**. The Random Forest model outperformed Gradient Boosting significantly. Crop type was found to be the most influential factor (60.87%), followed by pesticide use and temperature.

---

**StarInfoSec Internship Program** | contact@starinfosec.com
