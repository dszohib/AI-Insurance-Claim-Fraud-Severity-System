import os

from predict_claims import predict_claims
from generate_report import generate_report
from plot_graphs import plot_graphs

def run_pipeline():
    if not os.path.exists("data/insurance_claims.csv"):
        print("⚠️ Dataset missing. Generating dataset...")
        os.system("python src/generate_dataset.py")

    if not os.path.exists("models/fraud_model.pkl"):
        print("⚠️ Models missing. Training models...")
        os.system("python src/train_models.py")

    print("✅ Running predictions...")
    df = predict_claims()

    print("✅ Generating report...")
    generate_report(df)

    print("✅ Generating graphs...")
    plot_graphs()   # ✅ FIXED (no df)

    print("\n🔥 Full Insurance Fraud Pipeline Completed Successfully!")

if __name__ == "__main__":
    run_pipeline()
