import pandas as pd

SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def add_features(X):
    """Feature engineering shared by training and Streamlit app."""
    X = X.copy()

    X["TotalCharges"] = pd.to_numeric(
        X["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    ).fillna(0)

    X["tenure"] = pd.to_numeric(
        X["tenure"], errors="coerce"
    ).fillna(0)

    X["AvgMonthlySpend"] = (
        X["TotalCharges"] / X["tenure"].clip(lower=1)
    )

    X["NumServices"] = (X[SERVICES] == "Yes").sum(axis=1)

    return X


def load_data(path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blank -> NaN
    return df.drop_duplicates(subset="customerID").reset_index(drop=True)

def risk_category(p, threshold):
    if p >= max(0.60, threshold):
        return "High"
    return "Medium" if p >= threshold else "Low"
