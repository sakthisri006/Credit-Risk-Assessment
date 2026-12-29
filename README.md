# Credit Risk Assessment

**Intern ID:** CIS996

A machine learning credit underwriting and loan default risk assessment system built in Python using `scikit-learn` and `Streamlit`. It computes key banking ratios (Debt-to-Income, Loan-to-Income, EMI Burden), classifies borrower default risk using a Random Forest model, and provides an interactive underwriting dashboard.

## Project Structure
```text
Credit-risk-assessment/
├── data/
│   └── credit_applications.csv   # Historical borrower & loan default dataset
├── src/
│   ├── __init__.py
│   ├── features.py               # Financial ratio engineering & encoding
│   ├── model.py                  # Random Forest training, saving & risk grading
│   └── evaluate.py               # Classification metrics & feature importance plot
├── app/
│   └── dashboard.py              # Interactive Streamlit loan underwriting app
├── main.py                       # CLI training, evaluation & sample scoring script
├── requirements.txt              # Project dependencies
└── README.md
