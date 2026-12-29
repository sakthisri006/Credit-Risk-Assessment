import pandas as pd


def engineer_credit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create financial risk ratios and encode categorical columns."""
    data = df.copy()

    # Financial underwriting ratios
    data["debt_to_income"] = (data["existing_debt"] / data["annual_income"]).round(4)
    data["loan_to_income"] = (data["loan_amount"] / data["annual_income"]).round(4)
    monthly_income = data["annual_income"] / 12.0
    approx_monthly_emi = data["loan_amount"] / data["loan_term_months"]
    data["emi_burden_ratio"] = (approx_monthly_emi / monthly_income).round(4)

    # One-hot encode categorical fields
    categorical_cols = ["home_ownership", "loan_purpose"]
    existing_cats = [col for col in categorical_cols if col in data.columns]
    if existing_cats:
        data = pd.get_dummies(data, columns=existing_cats, drop_first=False, dtype=int)

    return data


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return all predictor columns excluding ID and target label."""
    excluded = {"applicant_id", "default"}
    return [col for col in df.columns if col not in excluded]
