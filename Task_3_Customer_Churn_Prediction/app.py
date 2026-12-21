"""Interactive Streamlit Demo for Task 3: Customer Churn Prediction."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

st.markdown("""
<style>
    .stApp { background-color: #0F1117; color: #E6EDF3; }
    .result-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 18px 22px;
        margin: 14px 0;
    }
    .risk-high { font-size: 28px; font-weight: 700; color: #F85149; }
    .risk-mod  { font-size: 28px; font-weight: 700; color: #D29922; }
    .risk-low  { font-size: 28px; font-weight: 700; color: #3FB950; }
    .driver-pill {
        display: inline-block;
        background-color: #21262D;
        border: 1px solid #30363D;
        border-radius: 6px;
        padding: 4px 10px;
        margin: 4px 6px 4px 0;
        font-size: 13px;
        color: #E6EDF3;
    }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = Path(__file__).parent / "models" / "churn_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


PRESETS = {
    "Custom Customer": {
        "CreditScore": 650, "Geography": "France", "Gender": "Female", "Age": 38,
        "Tenure": 5, "Balance": 75000.0, "NumOfProducts": 2, "HasCrCard": 1,
        "IsActiveMember": 1, "EstimatedSalary": 95000.0,
    },
    "High-Risk Profile (Inactive, Germany, Age 52, 3 Products)": {
        "CreditScore": 580, "Geography": "Germany", "Gender": "Female", "Age": 52,
        "Tenure": 2, "Balance": 135000.0, "NumOfProducts": 3, "HasCrCard": 1,
        "IsActiveMember": 0, "EstimatedSalary": 115000.0,
    },
    "Moderate-Risk Profile (Inactive, Age 45, 1 Product)": {
        "CreditScore": 620, "Geography": "France", "Gender": "Female", "Age": 45,
        "Tenure": 4, "Balance": 110000.0, "NumOfProducts": 1, "HasCrCard": 1,
        "IsActiveMember": 0, "EstimatedSalary": 88000.0,
    },
    "Low-Risk Loyal Profile (Active, Spain, Age 31, 2 Products)": {
        "CreditScore": 740, "Geography": "Spain", "Gender": "Male", "Age": 31,
        "Tenure": 7, "Balance": 0.0, "NumOfProducts": 2, "HasCrCard": 1,
        "IsActiveMember": 1, "EstimatedSalary": 82000.0,
    },
}

st.title("📉 Customer Churn Prediction")
st.caption("CodSoft ML Internship — Task 3 | Gradient Boosting Pipeline (ROC-AUC 0.871, Accuracy 87.2%) trained on 10,000 bank customers")

preset_name = st.selectbox("Load a customer profile preset or customize below:", list(PRESETS.keys()))
p = PRESETS[preset_name]

col1, col2 = st.columns(2)
with col1:
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"], index=["France", "Germany", "Spain"].index(p["Geography"]))
    gender = st.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(p["Gender"]))
    age = st.slider("Age", 18, 92, int(p["Age"]))
    tenure = st.slider("Tenure (Years)", 0, 10, int(p["Tenure"]))
    credit_score = st.slider("Credit Score", 350, 850, int(p["CreditScore"]))

with col2:
    num_products = st.selectbox("Number of Products", [1, 2, 3, 4], index=[1, 2, 3, 4].index(p["NumOfProducts"]))
    balance = st.number_input("Account Balance ($)", min_value=0.0, max_value=300000.0, value=float(p["Balance"]), step=1000.0)
    salary = st.number_input("Estimated Salary ($)", min_value=0.0, max_value=250000.0, value=float(p["EstimatedSalary"]), step=1000.0)
    is_active = st.selectbox("Active Member", [1, 0], index=0 if p["IsActiveMember"] == 1 else 1, format_func=lambda v: "Yes (Active)" if v == 1 else "No (Inactive)")
    has_card = st.selectbox("Has Credit Card", [1, 0], index=0 if p["HasCrCard"] == 1 else 1, format_func=lambda v: "Yes" if v == 1 else "No")

threshold = st.slider("Decision Threshold (0.50 = High Precision | 0.34 = F1-Optimal Recall)", 0.15, 0.75, 0.34, 0.01)

if st.button("Predict Churn Risk", type="primary", use_container_width=True):
    if not MODEL_PATH.exists():
        st.error(f"Model file not found at {MODEL_PATH}. Run `python src/train.py` first.")
    else:
        pipe = load_model()
        row = pd.DataFrame([{
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_products,
            "HasCrCard": has_card,
            "IsActiveMember": is_active,
            "EstimatedSalary": salary,
        }])
        prob = float(pipe.predict_proba(row)[0, 1])
        will_churn = prob >= threshold

        if prob >= 0.50:
            css_cls, tier = "risk-high", "HIGH / CRITICAL RISK"
        elif prob >= threshold:
            css_cls, tier = "risk-mod", "ELEVATED RISK (FLAGGED)"
        else:
            css_cls, tier = "risk-low", "LOW RISK (RETAINED)"

        verdict = "LIKELY TO CHURN" if will_churn else "LIKELY TO STAY"
        st.markdown(
            f'<div class="result-card">'
            f'<div>Prediction (Threshold {threshold:.2f}): <strong>{verdict}</strong></div>'
            f'<div class="{css_cls}">{prob * 100:.1f}% Churn Probability — {tier}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.progress(min(max(prob, 0.0), 1.0))

        # Contextual business risk signals based on dataset patterns
        signals = []
        if age >= 45:
            signals.append(f"Age {age} (older cohorts churn significantly more)")
        if num_products >= 3:
            signals.append(f"{num_products} products (82.7%–100% historical churn)")
        elif num_products == 2:
            signals.append("2 products (lowest historical churn: 7.6%)")
        if geography == "Germany":
            signals.append("Germany region (32.4% regional churn rate)")
        if is_active == 0:
            signals.append("Inactive member (26.9% vs 14.3% active churn)")
        if balance > 100000:
            signals.append(f"High balance (${balance:,.0f})")

        if signals:
            st.subheader("Key Risk & Retention Signals")
            pills = "".join(f'<span class="driver-pill">{s}</span>' for s in signals)
            st.markdown(pills, unsafe_allow_html=True)
