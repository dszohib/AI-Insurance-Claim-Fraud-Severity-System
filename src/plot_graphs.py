import os
import matplotlib.pyplot as plt
import pandas as pd

DATA_PATH = "outputs/fraud_predictions.csv"
OUTPUT_IMAGE = "outputs/fraud_risk_distribution.png"

def plot_graphs():
    # Ensure outputs folder exists
    os.makedirs("outputs", exist_ok=True)

    # Check if prediction file exists
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"❌ File not found: {DATA_PATH}\n"
            "Run predict_claims.py or run_pipeline.py first."
        )

    # Load dataframe
    df = pd.read_csv(DATA_PATH)

    # Check required column exists
    if "fraud_probability_percent" not in df.columns:
        raise ValueError("❌ Column 'fraud_probability_percent' not found in predictions file.")

    # Plot histogram
    plt.figure(figsize=(10, 6))
    plt.hist(df["fraud_probability_percent"], bins=30)
    plt.title("Fraud Probability Distribution")
    plt.xlabel("Fraud Probability (%)")
    plt.ylabel("Number of Claims")

    # Save plot
    plt.savefig(OUTPUT_IMAGE)
    plt.close()

    print(f"✅ Graph saved successfully: {OUTPUT_IMAGE}")

if __name__ == "__main__":
    plot_graphs()
