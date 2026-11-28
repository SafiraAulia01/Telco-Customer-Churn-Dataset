"""Generator data sintetis berskema Telco Churn (untuk unit test; bukan data asli)."""
import numpy as np
import pandas as pd


def make_synthetic_telco(n: int = 600, seed: int = 0) -> pd.DataFrame:
    r = np.random.RandomState(seed)
    yn = lambda p=0.5: np.where(r.rand(n) < p, "Yes", "No")
    internet = r.choice(["DSL", "Fiber optic", "No"], n, p=[.35, .45, .2])
    phone = yn(.9)
    tenure = r.randint(0, 73, n)
    monthly = np.round(20 + 60 * (internet != "No") + r.randn(n) * 8 + (internet == "Fiber optic") * 15, 2).clip(18.25)
    contract = r.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .2])
    addon = lambda: np.where(internet == "No", "No internet service", yn())
    df = pd.DataFrame({
        "customerID": [f"{i:04d}-XXXXX" for i in range(n)],
        "gender": r.choice(["Female", "Male"], n), "SeniorCitizen": r.binomial(1, .16, n),
        "Partner": yn(), "Dependents": yn(.3), "tenure": tenure, "PhoneService": phone,
        "MultipleLines": np.where(phone == "No", "No phone service", yn()),
        "InternetService": internet, "OnlineSecurity": addon(), "OnlineBackup": addon(),
        "DeviceProtection": addon(), "TechSupport": addon(), "StreamingTV": addon(), "StreamingMovies": addon(),
        "Contract": contract, "PaperlessBilling": yn(.6),
        "PaymentMethod": r.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n),
        "MonthlyCharges": monthly,
    })
    total = np.round(df["tenure"] * monthly, 2).astype(str)
    total = np.where(tenure == 0, " ", total)  # string kosong seperti data asli
    df["TotalCharges"] = total
    logit = -0.5 + 1.6 * (contract == "Month-to-month") - 0.04 * tenure + 0.01 * monthly
    df["Churn"] = np.where(r.rand(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    return df
