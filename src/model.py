import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from src.features import engineer_credit_features, get_feature_columns


class CreditRiskModel:
    """Machine learning pipeline for borrower default probability and risk grading."""

    def __init__(self, n_estimators: int = 150, random_state: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=6,
            class_weight="balanced",
            random_state=random_state,
        )
        self.feature_columns = []

    def train(self, raw_df: pd.DataFrame):
        """Engineer features, split data, fit Random Forest, and return test split."""
        processed = engineer_credit_features(raw_df)
        self.feature_columns = get_feature_columns(processed)

        X = processed[self.feature_columns]
        y = processed["default"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        self.model.fit(X_train, y_train)
        return X_test, y_test

    def predict_applicant(self, applicant_dict: dict) -> dict:
        """Predict default probability and risk category for a single borrower."""
        df = pd.DataFrame([applicant_dict])
        processed = engineer_credit_features(df)

        # Align columns with training schema
        for col in self.feature_columns:
            if col not in processed.columns:
                processed[col] = 0
        X_input = processed[self.feature_columns]

        default_prob = float(self.model.predict_proba(X_input)[0][1])

        if default_prob < 0.30:
            risk_grade = "LOW RISK (Approve)"
        elif default_prob < 0.65:
            risk_grade = "MODERATE RISK (Manual Review)"
        else:
            risk_grade = "HIGH RISK (Reject)"

        return {
            "Default Probability (%)": round(default_prob * 100, 2),
            "Risk Assessment": risk_grade,
            "Debt-to-Income Ratio": round(float(processed["debt_to_income"].iloc[0]), 2),
            "Loan-to-Income Ratio": round(float(processed["loan_to_income"].iloc[0]), 2),
        }

    def save(self, filepath: str = "outputs/credit_model.joblib"):
        """Persist trained model and feature schema to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({"model": self.model, "features": self.feature_columns}, filepath)

    @classmethod
    def load(cls, filepath: str = "outputs/credit_model.joblib"):
        """Load a previously saved model artifact."""
        bundle = joblib.load(filepath)
        instance = cls()
        instance.model = bundle["model"]
        instance.feature_columns = bundle["features"]
        return instance
