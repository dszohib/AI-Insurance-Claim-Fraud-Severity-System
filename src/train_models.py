import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, mean_absolute_error, r2_score

from preprocess import preprocess_data

DATA_PATH = "data/insurance_claims.csv"

def train_models():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("❌ Dataset not found. Run generate_dataset.py first.")

    df = pd.read_csv(DATA_PATH)

    X_scaled, y_fraud, y_payout, scaler, feature_names = preprocess_data(df)

    # Train-test split for fraud detection
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_fraud, test_size=0.2, random_state=42, stratify=y_fraud
    )

    fraud_model = RandomForestClassifier(
        n_estimators=400,
        max_depth=14,
        random_state=42
    )

    fraud_model.fit(X_train, y_train)
    fraud_preds = fraud_model.predict(X_test)

    print("\n✅ Fraud Detection Model Results:\n")
    print(classification_report(y_test, fraud_preds))

    # Train-test split for payout prediction
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_scaled, y_payout, test_size=0.2, random_state=42
    )

    payout_model = RandomForestRegressor(
        n_estimators=400,
        max_depth=15,
        random_state=42
    )

    payout_model.fit(X_train_r, y_train_r)
    payout_preds = payout_model.predict(X_test_r)

    print("\n✅ Payout Prediction Model Results:\n")
    print("MAE:", mean_absolute_error(y_test_r, payout_preds))
    print("R2 Score:", r2_score(y_test_r, payout_preds))

    os.makedirs("models", exist_ok=True)

    joblib.dump(fraud_model, "models/fraud_model.pkl")
    joblib.dump(payout_model, "models/payout_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(feature_names, "models/feature_names.pkl")

    print("\n✅ Models saved in models/ folder")

if __name__ == "__main__":
    train_models()
