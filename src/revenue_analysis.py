
from pathlib import Path
import json

import pandas as pd
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "subscriber_features.csv"
MODEL_PATH = ROOT / "models" / "best_churn_model.joblib"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading subscriber data...")

    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    print("Predicting churn probabilities...")

    X = df.drop(
        columns=[
            "subscriber_id",
            "churned",
            "last_recharge_date"
        ],
        errors="ignore"
    )

    df["predicted_churn_probability"] = model.predict_proba(X)[:, 1]

    # Estimate expected monthly revenue at risk.
    df["expected_revenue_at_risk"] = (
        df["monthly_price_inr"]
        * df["predicted_churn_probability"]
    )

    df["risk_category"] = pd.cut(
        df["predicted_churn_probability"],
        bins=[-0.001, 0.30, 0.60, 1.0],
        labels=["Low", "Medium", "High"]
    )

    print("Calculating revenue risk...")

    total_monthly_revenue = float(df["monthly_price_inr"].sum())

    total_revenue_at_risk = float(
        df["expected_revenue_at_risk"].sum()
    )

    high_risk = df[df["risk_category"] == "High"]

    summary = {
        "total_subscribers": int(len(df)),
        "total_monthly_revenue_inr": round(
            total_monthly_revenue, 2
        ),
        "expected_monthly_revenue_at_risk_inr": round(
            total_revenue_at_risk, 2
        ),
        "high_risk_subscribers": int(len(high_risk)),
        "high_risk_revenue_inr": round(
            float(high_risk["monthly_price_inr"].sum()), 2
        )
    }

    df.to_csv(
        OUTPUT_DIR / "revenue_risk_subscribers.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        OUTPUT_DIR / "revenue_risk_summary.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "revenue_risk_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nRevenue Risk Summary:")
    print(json.dumps(summary, indent=4))

    print("\nRevenue analysis completed successfully!")


if __name__ == "__main__":
    main()
