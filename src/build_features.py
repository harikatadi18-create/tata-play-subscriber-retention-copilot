
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = DATA_DIR / "processed"

AS_OF_DATE = pd.Timestamp("2026-03-31")
WINDOW_START = pd.Timestamp("2025-10-01")


def build_features():
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")

    # Parse recharge dates and retain the six-month observation window.
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

    window = recharges[
        recharges["recharge_date"].between(
            WINDOW_START, AS_OF_DATE, inclusive="both"
        )
    ].copy()

    # Count successful and failed recharges for each subscriber.
    counts = (
        window[window["status"].isin(["success", "failed"])]
        .pivot_table(
            index="subscriber_id",
            columns="status",
            values="recharge_id",
            aggfunc="count",
            fill_value=0,
        )
        .rename(
            columns={
                "success": "n_success_6m",
                "failed": "n_failed_6m",
            }
        )
    )

    # Ensure both count columns exist, even if a status is absent.
    for column in ["n_success_6m", "n_failed_6m"]:
        if column not in counts.columns:
            counts[column] = 0

    counts = counts[["n_success_6m", "n_failed_6m"]]

    # Find each subscriber's most recent successful recharge.
    last_success = (
        window[window["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    # Join recharge features to all subscribers.
    features = subscribers.merge(
        counts,
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )

    features = features.merge(
        last_success.rename("last_success_date"),
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )

    # Subscribers without recharge records receive zero counts.
    features[["n_success_6m", "n_failed_6m"]] = (
        features[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    )

    # Keep recency missing when no successful recharge exists.
    features["recency_days"] = (
        AS_OF_DATE - features["last_success_date"]
    ).dt.days

    # Remove the intermediate date column.
    features = features.drop(columns=["last_success_date"])

    # Save the modelling table, retaining target and ID but excluding leakage.
    leakage_columns = [
        "closure_request_logged",
        "next_cycle_recharge_inr",
    ]

    modelling = features.drop(columns=leakage_columns)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "subscriber_features.csv"
    modelling.to_csv(output_path, index=False)

    # Print validation details.
    print("FEATURE ENGINEERING COMPLETED")
    print("Output:", output_path)
    print("Rows:", len(modelling))
    print("Columns:", len(modelling.columns))
    print("Successful recharge count total:", modelling["n_success_6m"].sum())
    print("Failed recharge count total:", modelling["n_failed_6m"].sum())
    print("Missing recency values:", modelling["recency_days"].isna().sum())
    print("Missing recharge counts:")
    print(modelling[["n_success_6m", "n_failed_6m"]].isna().sum())
    print("Leakage columns present:", [
        col for col in leakage_columns if col in modelling.columns
    ])
    print("\nFeature table sample:")
    print(modelling.head(5).to_string(index=False))


if __name__ == "__main__":
    build_features()
