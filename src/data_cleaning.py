
from pathlib import Path
import pandas as pd
import json

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def clean_subscribers():
    print("\nCleaning subscriber data...")

    df = pd.read_csv(RAW_DIR / "subscribers.csv")
    original_rows = len(df)

    # Remove duplicate subscriber records
    df = df.drop_duplicates(subset="subscriber_id", keep="first")

    # Standardize city names
    city_mapping = {
        "mumbai": "Mumbai",
        "bombay": "Mumbai",
        "delhi": "Delhi",
        "new delhi": "Delhi",
        "chennai": "Chennai",
        "madras": "Chennai",
        "bengaluru": "Bengaluru",
        "bangalore": "Bengaluru",
        "hyderabad": "Hyderabad",
        "hyd": "Hyderabad",
        "pune": "Pune",
        "kolkata": "Kolkata",
        "calcutta": "Kolkata"
    }

    df["city"] = (
        df["city"].astype(str).str.strip().str.lower()
        .map(city_mapping)
    )

    # Standardize auto-renew values
    renew_mapping = {
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    }

    df["auto_renew"] = (
        df["auto_renew"].astype(str).str.strip().str.lower()
        .map(renew_mapping)
    )

    # Handle invalid and missing ages
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df.loc[(df["age"] < 18) | (df["age"] > 100), "age"] = pd.NA
    df["age"] = df["age"].fillna(df["age"].median())

    # Handle missing payment modes
    df["payment_mode"] = df["payment_mode"].fillna("Unknown")
    df["payment_mode"] = df["payment_mode"].astype(str).str.strip().str.title()

    # Keep future-cycle recharge missing values as missing
    # It will not be used as a churn prediction feature.
    
    df["churned"] = df["churned"].astype(int)

    output_path = PROCESSED_DIR / "clean_subscribers.csv"
    df.to_csv(output_path, index=False)

    print(f"Original rows: {original_rows}")
    print(f"Clean rows: {len(df)}")
    print(f"Removed duplicates: {original_rows - len(df)}")
    print(f"Saved: {output_path}")

    return df


def clean_recharges(valid_subscriber_ids):
    print("\nCleaning recharge data...")

    df = pd.read_csv(RAW_DIR / "recharges.csv")
    original_rows = len(df)

    # Remove exact duplicate transactions
    df = df.drop_duplicates()

    # Convert recharge amount into numeric values
    df["amount_inr"] = (
        df["amount_inr"].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("INR", "", regex=False)
        .str.strip()
    )
    df["amount_inr"] = pd.to_numeric(
        df["amount_inr"], errors="coerce"
    )

    # Standardize status and channel
    df["status"] = df["status"].astype(str).str.strip().str.title()
    df["channel"] = df["channel"].astype(str).str.strip().str.lower()

    # Convert recharge date
    df["recharge_date"] = pd.to_datetime(
        df["recharge_date"], errors="coerce"
    )

    # Remove invalid amounts and dates
    df = df.dropna(subset=["amount_inr", "recharge_date"])

    # Remove recharge records without a matching subscriber
    df = df[df["subscriber_id"].isin(valid_subscriber_ids)]

    output_path = PROCESSED_DIR / "clean_recharges.csv"
    df.to_csv(output_path, index=False)

    print(f"Original rows: {original_rows}")
    print(f"Clean rows: {len(df)}")
    print(f"Removed records: {original_rows - len(df)}")
    print(f"Saved: {output_path}")

    return df


def main():
    subscribers = clean_subscribers()

    recharges = clean_recharges(
        set(subscribers["subscriber_id"])
    )

    summary = {
        "clean_subscribers": len(subscribers),
        "clean_recharges": len(recharges),
        "missing_subscriber_values": int(
            subscribers.isnull().sum().sum()
        ),
        "missing_recharge_values": int(
            recharges.isnull().sum().sum()
        )
    }

    summary_path = PROCESSED_DIR / "cleaning_summary.json"

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=4)

    print("\nCleaning completed successfully!")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
