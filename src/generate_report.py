import os

def generate_report(df):
    os.makedirs("outputs", exist_ok=True)

    report_path = "outputs/fraud_report.txt"

    total = len(df)
    fraud_count = len(df[df["fraud_prediction"] == 1])
    non_fraud_count = total - fraud_count

    avg_fraud_prob = df["fraud_probability_percent"].mean()
    avg_payout_pred = df["predicted_payout_amount"].mean()

    high_risk = len(df[df["fraud_probability_percent"] >= 80])

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("==============================================\n")
        f.write(" AI INSURANCE CLAIM FRAUD DETECTION REPORT\n")
        f.write("==============================================\n\n")

        f.write(f"Total Claims Analyzed: {total}\n")
        f.write(f"Fraud Predictions: {fraud_count}\n")
        f.write(f"Non-Fraud Predictions: {non_fraud_count}\n\n")

        f.write("Summary Statistics:\n")
        f.write(f"Average Fraud Probability: {avg_fraud_prob:.2f}%\n")
        f.write(f"Average Predicted Payout: {avg_payout_pred:.2f}\n")
        f.write(f"High Risk Claims (>=80% fraud probability): {high_risk}\n\n")

        f.write("Recommendation:\n")
        if high_risk > total * 0.15:
            f.write("- Many high-risk claims detected. Immediate investigation needed.\n")
        else:
            f.write("- Fraud risk is moderate. Manual audit for top suspicious claims recommended.\n")

        f.write("\nReport Generated Successfully.\n")

    print(f"✅ Fraud report saved: {report_path}")
