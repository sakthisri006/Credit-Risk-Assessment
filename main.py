import pandas as pd
from src.model import CreditRiskModel
from src.evaluate import evaluate_model, save_feature_importance_chart


def main():
    print("=== Credit Risk Assessment Engine ===")
    df = pd.read_csv("data/credit_applications.csv")

    engine = CreditRiskModel()
    X_test, y_test = engine.train(df)
    engine.save("outputs/credit_model.joblib")

    metrics = evaluate_model(engine.model, X_test, y_test)
    print("\n--- Model Validation Metrics ---")
    for k, v in metrics.items():
        print(f"{k:<20}: {v}")

    save_feature_importance_chart(engine.model, engine.feature_columns, "outputs/feature_importance.png")

    # Test with a sample new loan applicant
    sample_applicant = {
        "age": 29,
        "annual_income": 550000,
        "credit_score": 615,
        "loan_amount": 320000,
        "loan_term_months": 48,
        "existing_debt": 210000,
        "employment_years": 2,
        "home_ownership": "RENT",
        "loan_purpose": "Personal",
    }

    assessment = engine.predict_applicant(sample_applicant)
    print("\n--- Sample Loan Applicant Risk Report ---")
    for k, v in assessment.items():
        print(f"{k:<25}: {v}")


if __name__ == "__main__":
    main()
