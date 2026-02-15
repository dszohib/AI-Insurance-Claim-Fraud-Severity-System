import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    df = df.copy()

    y_fraud = df["is_fraud"]
    y_payout = df["approved_payout_amount"]

    X = df.drop(columns=["is_fraud", "approved_payout_amount", "claim_id"])

    X = pd.get_dummies(X, drop_first=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y_fraud, y_payout, scaler, list(X.columns)
