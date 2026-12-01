from pathlib import Path
import json
import re

import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
REPORT_DIR = BASE_DIR / "reports"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def save_json(data, path):
    """Save a Python dictionary as a formatted JSON file."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)


def audit_table(df):
    """Report shape, data types and missing-value statistics for every column."""
    missing = df.isna().sum()

    return {
        "shape": list(df.shape),
        "columns": {
            column: {
                "dtype": str(df[column].dtype),
                "missing_count": int(missing[column]),
                "missing_percentage": round(
                    missing[column] / len(df) * 100, 2
                )
            }
            for column in df.columns
        }
    }


def audit_raw_data():
    """Audit the raw subscriber and recharge tables against the assignment."""
    subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
    recharges = pd.read_csv(RAW_DIR / "recharges.csv")

    # Count values that are not plain numeric strings.
    amount_text = recharges["amount_inr"].astype("string").str.strip()
    plain_number = amount_text.str.fullmatch(
        r"-?\d+(\.\d+)?", na=False
    )

    report = {
        "subscribers": audit_table(subscribers),
        "recharges": audit_table(recharges),
        "reference_checks": {
            "subscriber_rows": len(subscribers),
            "subscriber_exact_duplicates": int(
                subscribers.duplicated().sum()
            ),
            "distinct_subscriber_ids": int(
                subscribers["subscriber_id"].nunique()
            ),
            "blank_age": int(subscribers["age"].isna().sum()),
            "age_outside_10_100": int(
                (
                    pd.to_numeric(subscribers["age"], errors="coerce")
                    .dropna()
                    .pipe(lambda s: (s < 10) | (s > 100))
                ).sum()
            ),
            "blank_payment_mode": int(
                subscribers["payment_mode"].isna().sum()
            ),
            "distinct_raw_cities": int(subscribers["city"].nunique()),
            "distinct_raw_auto_renew": int(
                subscribers["auto_renew"].nunique()
            ),
            "blank_next_cycle_recharge": int(
                subscribers["next_cycle_recharge_inr"].isna().sum()
            ),
            "recharge_rows": len(recharges),
            "recharge_exact_duplicates": int(
                recharges.duplicated().sum()
            ),
            "distinct_recharge_ids": int(
                recharges["recharge_id"].nunique()
            ),
            "amounts_not_plain_numbers": int((~plain_number).sum()),
            "distinct_raw_statuses": int(recharges["status"].nunique()),
            "orphan_recharge_rows": int(
                (~recharges["subscriber_id"].isin(
                    subscribers["subscriber_id"]
                )).sum()
            )
        }
    }

    save_json(report, REPORT_DIR / "raw_data_audit.json")

    print("\nRAW DATA AUDIT")
    print(json.dumps(report["reference_checks"], indent=4))
    print("\nFull column audit saved to reports/raw_data_audit.json")

    return report


def clean_subscribers():
    """Remove exact duplicates and standardise subscriber fields without imputation."""
    print("\nCleaning subscriber data...")

    df = pd.read_csv(RAW_DIR / "subscribers.csv")
    original_rows = len(df)

    # Remove exact duplicate rows only.
    df = df.drop_duplicates().copy()

    # Standardise city spellings.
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
        df["city"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(city_mapping)
    )

    # Standardise auto-renew values to Yes / No.
    renew_mapping = {
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    }

    df["auto_renew"] = (
        df["auto_renew"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(renew_mapping)
    )

    # Convert age to numeric and mark values outside 10–100 as missing.
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    invalid_age = (df["age"] < 10) | (df["age"] > 100)
    invalid_age_count = int(invalid_age.sum())
    df.loc[invalid_age, "age"] = pd.NA

    # Standardise non-missing payment modes; do not fill missing values.
    df["payment_mode"] = (
        df["payment_mode"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    df["churned"] = pd.to_numeric(
        df["churned"], errors="raise"
    ).astype(int)

    output_path = CLEAN_DIR / "subscribers.csv"
    df.to_csv(output_path, index=False)

    print(f"Original rows: {original_rows}")
    print(f"Clean rows: {len(df)}")
    print(f"Exact duplicate rows removed: {original_rows - len(df)}")
    print(f"Invalid ages converted to missing: {invalid_age_count}")
    print(f"Missing ages retained: {df['age'].isna().sum()}")
    print(f"Missing payment modes retained: {df['payment_mode'].isna().sum()}")
    print(f"Churned subscribers: {df['churned'].sum()}")
    print(f"Saved: {output_path}")

    return df


def clean_recharges(valid_subscribers):
    """Clean recharge transactions and rebuild invalid amounts from subscriber plans."""
    print("\nCleaning recharge data...")

    df = pd.read_csv(RAW_DIR / "recharges.csv")
    original_rows = len(df)

    # Remove exact duplicate transactions first.
    df = df.drop_duplicates().copy()
    after_duplicates = len(df)

    # Remove recharge rows for unknown subscribers.
    df = df[df["subscriber_id"].isin(valid_subscribers["subscriber_id"])].copy()
    after_orphans = len(df)

    # Convert amounts that can be parsed after removing comma separators.
    original_amounts = df["amount_inr"].copy()
    amount_text = (
        original_amounts
        .astype("string")
        .str.strip()
        .str.replace(",", "", regex=False)
    )

    numeric_amounts = pd.to_numeric(amount_text, errors="coerce")
    invalid_amount_mask = numeric_amounts.isna()
    invalid_amount_count = int(invalid_amount_mask.sum())

    # Rebuild invalid amounts using the subscriber's monthly recharge amount.
    monthly_amounts = valid_subscribers.set_index(
        "subscriber_id"
    )["monthly_recharge_inr"]

    fallback = df["subscriber_id"].map(monthly_amounts)

    if fallback[invalid_amount_mask].isna().any():
        raise ValueError(
            "Some invalid recharge amounts could not be rebuilt "
            "because the subscriber's monthly recharge amount is missing."
        )

    numeric_amounts.loc[invalid_amount_mask] = fallback.loc[
        invalid_amount_mask
    ]

    df["amount_inr"] = numeric_amounts.astype(float)

    # Standardise status to lowercase.
    df["status"] = (
        df["status"].astype("string").str.strip().str.lower()
    )

    # Parse recharge dates.
    df["recharge_date"] = pd.to_datetime(
        df["recharge_date"], errors="coerce"
    )

    if df["recharge_date"].isna().any():
        raise ValueError(
            "Recharge dates contain invalid or missing values. "
            "Inspect the raw data before proceeding."
        )

    output_path = CLEAN_DIR / "recharges.csv"
    df.to_csv(output_path, index=False, date_format="%Y-%m-%d")

    print(f"Original rows: {original_rows}")
    print(f"Exact duplicate rows removed: {original_rows - after_duplicates}")
    print(f"Orphan rows removed: {after_duplicates - after_orphans}")
    print(f"Invalid amounts rebuilt: {invalid_amount_count}")
    print(f"Clean recharge rows: {len(df)}")
    print(f"Saved: {output_path}")

    return df, invalid_amount_count


def copy_plans():
    """Copy the original plans table unchanged into the clean data folder."""
    source = RAW_DIR / "plans.csv"
    destination = CLEAN_DIR / "plans.csv"

    plans = pd.read_csv(source)
    plans.to_csv(destination, index=False)

    print(f"Plans copied unchanged: {len(plans)} rows")
    print(f"Saved: {destination}")

    return plans


def main():
    """Run the raw audit and create all three clean Part A tables."""
    audit_raw_data()

    subscribers = clean_subscribers()
    recharges, invalid_amounts_rebuilt = clean_recharges(subscribers)
    plans = copy_plans()

    summary = {
        "clean_subscribers": len(subscribers),
        "clean_recharges": len(recharges),
        "clean_plans": len(plans),
        "missing_subscriber_values": int(
            subscribers.isna().sum().sum()
        ),
        "missing_recharge_values": int(
            recharges.isna().sum().sum()
        ),
        "missing_values_imputed": 0,
        "invalid_recharge_amounts_rebuilt": invalid_amounts_rebuilt
    }

    save_json(summary, REPORT_DIR / "cleaning_summary.json")

    print("\nPART A CLEANING SUMMARY")
    print(json.dumps(summary, indent=4))
    print("\nPart A data cleaning completed.")


if __name__ == "__main__":
    main()
