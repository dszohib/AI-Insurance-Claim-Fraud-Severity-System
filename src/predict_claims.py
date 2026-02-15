import pandas as pd
import os
import joblib

DATA_PATH = "data/insurance_claims.csv"

def predict_claims():
    if not os.path.exists("models/fraud_model.pkl"):
        raise FileNotFoundError("❌ Fraud model missing. Run train_models.py first.")

    df = pd.read_csv(DATA_PATH)

    fraud_model = joblib.load("models/fraud_model.pkl")
    payout_model = joblib.load("models/payout_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    feature_names = joblib.load("models/feature_names.pkl")

    X = df.drop(columns=["is_fraud", "approved_payout_amount", "claim_id"])
    X = pd.get_dummies(X, drop_first=True)

    for col in feature_names:
        if col not in X.columns:
            X[col] = 0

    X = X[feature_names]

    X_scaled = scaler.transform(X)

    fraud_prob = fraud_model.predict_proba(X_scaled)[:, 1] * 100
    fraud_pred = fraud_model.predict(X_scaled)

    payout_pred = payout_model.predict(X_scaled)

    df["fraud_probability_percent"] = fraud_prob.round(2)
    df["fraud_prediction"] = fraud_pred
    df["predicted_payout_amount"] = payout_pred.round(2)

    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/fraud_predictions.csv", index=False)

    print("✅ Predictions saved: outputs/fraud_predictions.csv")

    return df

if __name__ == "__main__":
    predict_claims()
