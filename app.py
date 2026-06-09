import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Loan Amount Predictor",
    page_icon="🏦",
    layout="centered"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f0f4f8; }
    .stApp { font-family: 'Segoe UI', sans-serif; }
    .title-box {
        background: linear-gradient(135deg, #1a3c5e, #2d7dd2);
        padding: 2rem 2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .title-box h1 { color: white; font-size: 2rem; margin: 0; }
    .title-box p  { color: #c8dff5; font-size: 0.95rem; margin-top: 0.4rem; }
    .section-header {
        background: #1a3c5e;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: 600;
        margin: 1.2rem 0 0.6rem;
        font-size: 0.95rem;
        letter-spacing: 0.05em;
    }
    .result-card {
        background: linear-gradient(135deg, #1a3c5e, #2d7dd2);
        color: white;
        padding: 1.8rem;
        border-radius: 12px;
        text-align: center;
        margin-top: 1.5rem;
    }
    .result-card h2 { margin: 0 0 0.3rem; font-size: 1rem; opacity: 0.85; }
    .result-card h1 { margin: 0; font-size: 2.8rem; font-weight: 700; }
    div[data-testid="stButton"] > button {
        background: linear-gradient(135deg, #1a3c5e, #2d7dd2);
        color: white;
        border: none;
        padding: 0.7rem 2rem;
        border-radius: 8px;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
        cursor: pointer;
        transition: opacity 0.2s;
    }
    div[data-testid="stButton"] > button:hover { opacity: 0.88; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("credit_regression_model.pkl")

prod   = load_model()
model  = prod["model"]
ohe    = prod["cat_encod"]
scaler = prod["num_encod"]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-box">
  <h1>🏦 Credit Loan Amount Predictor</h1>
  <p>Fill in the applicant details below to get an estimated loan amount</p>
</div>
""", unsafe_allow_html=True)

# ── Form ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">👤 Personal Information</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    age    = st.number_input("Age", min_value=18, max_value=100, value=30)
with col2:
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
with col3:
    existing_customer = st.selectbox("Existing Customer", ["Yes", "No"])

col4, col5 = st.columns(2)
with col4:
    state = st.selectbox("State", [
        "Delhi", "Gujarat", "Karnataka", "Kerala", "Maharashtra",
        "Rajasthan", "Tamil Nadu", "Telangana", "Uttar Pradesh", "West Bengal"
    ])
with col5:
    city = st.selectbox("City", [
        "Ahmedabad", "Bengaluru", "Bishanpura", "Channarayapatna",
        "Chennai", "Coimbatore", "Dhulagori", "Hyderabad", "Jaipur",
        "Kanpur", "Kochi", "Kolkata", "Lucknow", "Manjari", "Mumbai",
        "Mysuru", "Nagpur", "Nellikuppam", "New Delhi", "Pune",
        "Surat", "Thiruvananthapuram", "Udaipur"
    ])

st.markdown('<div class="section-header">💼 Financial & Employment Details</div>', unsafe_allow_html=True)

col6, col7 = st.columns(2)
with col6:
    income = st.number_input("Annual Income (₹)", min_value=0, value=500000, step=10000)
    employment_profile = st.selectbox("Employment Profile", [
        "Salaried", "Self-Employed", "Freelancer", "Student", "Unemployed"
    ])
with col7:
    credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=700)
    occupation = st.selectbox("Occupation", [
        "Software Engineer", "Banker", "Business Owner", "Civil Servant",
        "Contractor", "Doctor", "Farmer", "Graphic Designer",
        "Independent Consultant", "Photographer", "Shopkeeper",
        "Student", "Teacher", "Writer"
    ])

st.markdown('<div class="section-header">📋 Loan & Credit Profile</div>', unsafe_allow_html=True)

col8, col9 = st.columns(2)
with col8:
    credit_history_length = st.number_input("Credit History Length (years)", min_value=0, max_value=40, value=5)
    loan_tenure           = st.number_input("Loan Tenure (months)", min_value=1, max_value=360, value=60)
with col9:
    num_existing_loans = st.number_input("Number of Existing Loans", min_value=0, max_value=20, value=1)
    ltv_ratio          = st.number_input("LTV Ratio (%)", min_value=0.0, max_value=100.0, value=75.0, step=0.1)

profile_score = st.slider("Profile Score", min_value=0, max_value=100, value=65)

# ── Prediction ────────────────────────────────────────────────────────────────
if st.button("🔍 Predict Loan Amount"):
    # Numerical features
    num_input = pd.DataFrame([[
        age, income, credit_score, credit_history_length,
        num_existing_loans, loan_tenure, ltv_ratio, profile_score
    ]], columns=[
        "Age", "Income", "Credit Score", "Credit History Length",
        "Number of Existing Loans", "Loan Tenure", "LTV Ratio", "Profile Score"
    ])

    # Categorical features
    cat_input = pd.DataFrame([[
        gender, existing_customer, state, city, employment_profile, occupation
    ]], columns=[
        "Gender", "Existing Customer", "State", "City",
        "Employment Profile", "Occupation"
    ])

    num_transformed = scaler.transform(num_input)
    cat_transformed = ohe.transform(cat_input)

    num_df = pd.DataFrame(num_transformed, columns=num_input.columns)
    cat_df = pd.DataFrame(cat_transformed, columns=ohe.get_feature_names_out())

    X_pred = pd.concat([num_df, cat_df], axis=1)

    pred_raw = model.predict(X_pred)

    # model.predict returns a 2D array e.g. [[107922.8]] — flatten safely
    predicted_loan = float(np.array(pred_raw).flatten()[0])

    st.markdown(f"""
    <div class="result-card">
      <h2>Estimated Loan Amount</h2>
      <h1>&#8377; {predicted_loan:,.2f}</h1>
      <p style="opacity:0.75;font-size:0.85rem;margin-top:0.6rem;">
        Predicted by KNN Regressor based on your credit profile
      </p>
    </div>
    """, unsafe_allow_html=True)

    # Breakdown expander
    with st.expander("📊 Input Summary"):
        summary = {
            "Age": age, "Gender": gender, "Existing Customer": existing_customer,
            "State": state, "City": city, "Income (₹)": f"{income:,}",
            "Credit Score": credit_score, "Employment Profile": employment_profile,
            "Occupation": occupation, "Credit History Length": credit_history_length,
            "Number of Existing Loans": num_existing_loans,
            "Loan Tenure (months)": loan_tenure, "LTV Ratio (%)": ltv_ratio,
            "Profile Score": profile_score
        }
        st.table(pd.DataFrame(summary.items(), columns=["Feature", "Value"]))

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>Built with ❤️ using KNN Regressor · Innomatics Research Labs</small></center>",
    unsafe_allow_html=True
)
