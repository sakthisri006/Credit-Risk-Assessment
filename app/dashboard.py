import os
import sys
import pandas as pd
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model import CreditRiskModel

st.set_page_config(page_title="Credit Risk Assessment", layout="wide")
st.title("Credit Risk Assessment & Loan Underwriting System")
st.caption("Machine learning default prediction and financial ratio analysis")

# Train or load model
raw_df = pd.read_csv("data/credit_applications.csv")
risk_engine = CreditRiskModel()
risk_engine.train(raw_df)

st.subheader("Applicant Financial Profile")
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Applicant Age", min_value=18, max_value=75, value=30)
    annual_income = st.number_input("Annual Income (₹)", min_value=100000, max_value=10000000, value=750000, step=25000)
    credit_score = st.slider("Credit Score (300 - 900)", min_value=300, max_value=900, value=720)

with col2:
    loan_amount = st.number_input("Requested Loan Amount (₹)", min_value=25000, max_value=5000000, value=250000, step=25000)
    loan_term_months = st.selectbox("Loan Tenure (Months)", [12, 24, 36, 48, 60], index=2)
    existing_debt = st.number_input("Existing Total Debt (₹)", min_value=0, max_value=5000000, value=80000, step=10000)

with col3:
    employment_years = st.number_input("Years at Current Employment", min_value=0, max_value=40, value=4)
    home_ownership = st.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN"])
    loan_purpose = st.selectbox("Loan Purpose", ["Education", "Personal", "Business", "Home_Improvement", "Vehicle", "Medical", "Debt_Consolidation"])

if st.button("Assess Credit Risk", type="primary"):
    applicant = {
        "age": age,
        "annual_income": annual_income,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "loan_term_months": loan_term_months,
        "existing_debt": existing_debt,
        "employment_years": employment_years,
        "home_ownership": home_ownership,
        "loan_purpose": loan_purpose,
    }
    result = risk_engine.predict_applicant(applicant)

    st.divider()
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Risk Decision", result["Risk Assessment"])
    r2.metric("Default Probability", f"{result['Default Probability (%)']}%")
    r3.metric("Debt-to-Income (DTI)", result["Debt-to-Income Ratio"])
    r4.metric("Loan-to-Income (LTI)", result["Loan-to-Income Ratio"])
