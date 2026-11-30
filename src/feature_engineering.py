
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")


def create_features():
    print("Loading cleaned datasets...")

    subscribers = pd.read_csv(
        PROCESSED_DIR / "clean_subscribers.csv"
    )
    recharges = pd.read_csv(
        PROCESSED_DIR / "clean_recharges.csv",
        parse_dates=["recharge_date"]
    )
    plans = pd.read_csv(DATA_DIR / "raw" / "plans.csv")

    # Join subscriber information with plan information
    df = subscribers.merge(
        plans,
        on="plan_id",
        how="left",
        validate="many_to_one"
    )

    # Only use recharge history available on the snapshot date
    recharges = recharges[
        recharges["recharge_date"] <= SNAPSHOT_DATE
    ].copy()

    recharges["is_success"] = (
        recharges["status"].str.lower() == "success"
    ).astype(int)

    # Aggregate recharge information for each subscriber
    recharge_features = recharges.groupby(
        "subscriber_id"
    ).agg(
        total_recharges=("recharge_id", "count"),
        successful_recharges=("is_success", "sum"),
        total_recharge_amount=("amount_inr", "sum"),
        average_recharge_amount=("amount_inr", "mean"),
        last_recharge_date=("recharge_date", "max")
    ).reset_index()

    recharge_features["failed_recharges"] = (
        recharge_features["total_recharges"]
        - recharge_features["successful_recharges"]
    )

    recharge_features["recharge_success_rate"] = (
        recharge_features["successful_recharges"]
        / recharge_features["total_recharges"]
    )

    recharge_features["days_since_last_recharge"] = (
        SNAPSHOT_DATE - recharge_features["last_recharge_date"]
    ).dt.days

    # Merge recharge features with subscriber information
    df = df.merge(
        recharge_features,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    # Subscribers without recharge records
    numeric_columns = [
        "total_recharges",
        "successful_recharges",
        "total_recharge_amount",
        "average_recharge_amount",
        "failed_recharges"
    ]

    df[numeric_columns] = df[numeric_columns].fillna(0)
    df["recharge_success_rate"] = (
        df["recharge_success_rate"].fillna(0)
    )

    # Keep missing recency distinguishable from zero days
    # No recharge record means recency is unknown.
    
    # Remove fields that can leak future churn information
    leakage_columns = [
        "next_cycle_recharge_inr",
        "closure_request_logged"
    ]

    df = df.drop(columns=leakage_columns, errors="ignore")

    output_path = PROCESSED_DIR / "subscriber_features.csv"
    df.to_csv(output_path, index=False)

    print("\nFeature engineering completed!")
    print("Dataset shape:", df.shape)
    print("Saved:", output_path)
    print("\nMissing values:")
    print(df.isnull().sum().to_string())

    return df


if __name__ == "__main__":
    create_features()
