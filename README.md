# 🏦 Credit Loan Amount Predictor — Streamlit App

A machine learning web application that predicts loan amounts using a KNN Regressor trained on credit data.

---

## 📁 Project Structure

```
credit_loan_app/
├── app.py                        # Streamlit application
├── credit_regression_model.pkl   # Trained KNN model + encoders
├── requirements.txt              # Pinned dependencies
└── README.md                     # This file
```

---

## ⚙️ Setup Instructions

### Step 1 — Create & activate virtual environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Run the app

```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 🧠 Model Details

| Item              | Detail                        |
|-------------------|-------------------------------|
| Algorithm         | K-Nearest Neighbors Regressor |
| Feature Scaling   | MinMaxScaler (numerical)      |
| Encoding          | OneHotEncoder (categorical)   |
| Target            | Loan Amount (MinMax scaled)   |
| Saved Artifacts   | model, cat_encod, num_encod   |

---

## 📝 Note on Output

Predictions are returned in **normalized [0, 1]** range because the `y_scaler`
was not saved in the `.pkl` file. To display actual ₹ amounts, retrain and save:

```python
joblib.dump({
    'model': model,
    'cat_encod': OHE,
    'num_encod': scaler,
    'y_scaler': y_scaler   # ← add this line
}, 'credit_regression_model.pkl')
```

---

*Built as part of Innomatics Research Labs Data Science course.*
