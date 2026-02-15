import pandas as pd
import numpy as np
import os

OUTPUT_PATH = "data/insurance_claims.csv"

def generate_dataset(n=2500):
    np.random.seed(42)

    accident_types = ["Minor", "Moderate", "Major", "Total Loss"]
    vehicle_types = ["Sedan", "SUV", "Truck", "Bike", "Luxury"]
    cities = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Pune", "Chennai"]

    df = pd.DataFrame({
        "claim_id": range(1, n + 1),
        "customer_age": np.random.randint(18, 70, n),
        "vehicle_type": np.random.choice(vehicle_types, n),
        "city": np.random.choice(cities, n),
        "policy_years": np.random.randint(0, 15, n),
        "previous_claims": np.random.randint(0, 8, n),
        "accident_type": np.random.choice(accident_types, n),
        "reported_damage_cost": np.random.randint(5000, 500000, n),
        "police_report_filed": np.random.choice([0, 1], n, p=[0.3, 0.7]),
        "hospital_visit": np.random.choice([0, 1], n, p=[0.7, 0.3]),
        "days_after_accident_reported": np.random.randint(0, 60, n),
        "claim_channel": np.random.choice(["Agent", "Online", "Call Center"], n),
        "income_level": np.random.choice(["Low", "Medium", "High"], n, p=[0.4, 0.45, 0.15]),
    })

    # Fraud score generation logic
    fraud_score = (
        df["previous_claims"] * 8 +
        (df["days_after_accident_reported"] > 15).astype(int) * 12 +
        (df["police_report_filed"] == 0).astype(int) * 15 +
        (df["vehicle_type"] == "Luxury").astype(int) * 8 +
        (df["income_level"] == "Low").astype(int) * 5 +
        (df["reported_damage_cost"] > 250000).astype(int) * 10
    )

    fraud_probability = fraud_score / fraud_score.max()

    df["is_fraud"] = (fraud_probability > np.random.uniform(0.3, 0.8, n)).astype(int)

    # Payout amount logic (regression target)
    payout = (
        df["reported_damage_cost"] * np.random.uniform(0.4, 0.95, n) -
        df["is_fraud"] * np.random.uniform(20000, 150000, n) -
        df["previous_claims"] * 5000
    )

    payout = payout.clip(lower=0)
    df["approved_payout_amount"] = payout.round(2)

    return df

def main():
    os.makedirs("data", exist_ok=True)

    df = generate_dataset(3000)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"✅ Dataset generated: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
