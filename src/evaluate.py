import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute standard credit risk classification metrics."""
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy (%)": round(accuracy_score(y_test, preds) * 100, 2),
        "Precision (%)": round(precision_score(y_test, preds, zero_division=0) * 100, 2),
        "Recall (%)": round(recall_score(y_test, preds, zero_division=0) * 100, 2),
        "F1-Score (%)": round(f1_score(y_test, preds, zero_division=0) * 100, 2),
        "ROC-AUC Score": round(roc_auc_score(y_test, probs), 4),
    }


def save_feature_importance_chart(
    model, feature_names: list, output_path: str = "outputs/feature_importance.png"
):
    """Plot and save top credit risk drivers from the Random Forest model."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True).tail(10)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    importances.plot(kind="barh", color="#1f77b4", ax=ax)
    ax.set_title("Top Credit Risk Drivers (Feature Importance)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Relative Importance Score")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Feature importance chart saved to '{output_path}'")
    plt.close()
