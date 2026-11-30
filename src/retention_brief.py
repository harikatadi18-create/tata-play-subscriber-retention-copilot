
import json
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from src.llm_client import chat_completion, reset_usage, save_usage, USAGE
from src.schemas import RetentionRecommendation


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
POLICY_DIR = ROOT / "data" / "policies"
OUTPUT_DIR = ROOT / "outputs"

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")
SYSTEM_PROMPT = """
You are a subscriber retention recommendation assistant.
RETENTION BRIEF
Use only the supplied policy context.
Return one valid JSON object with these fields:
subscriber_id, risk_band, recommended_action, policy_source.
Do not invent policy rules or policy sources.
"""


def load_policy_context():
    policy_files = [
        "retention_offers_policy.txt",
        "cancellation_policy.txt",
    ]

    blocks = []
    for filename in policy_files:
        path = POLICY_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Policy file not found: {path}")

        content = path.read_text(encoding="utf-8")
        blocks.append(f"[{filename}]\n{content}")

    return "\n\n".join(blocks)


def load_failed_recharge_counts():
    path = DATA_DIR / "clean_recharges.csv"
    recharges = pd.read_csv(path)

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )
    recharges["status"] = recharges["status"].astype(str).str.strip().str.lower()

    six_month_start = SNAPSHOT_DATE - pd.DateOffset(months=6)

    recent_failed = recharges[
        (recharges["status"] == "failed")
        & (recharges["recharge_date"] >= six_month_start)
        & (recharges["recharge_date"] <= SNAPSHOT_DATE)
    ]

    return recent_failed.groupby("subscriber_id").size().to_dict()


def build_recommendation(row, failed_count, policy_context):
    subscriber_id = str(row["subscriber_id"])
    risk_band = str(row["risk_category"])
    tenure = int(row["tenure_months"])

    # Closure requests outside the High risk band go directly
    # to the retention desk rather than receiving an automatic offer.
    closure_requested = str(row["closure_request_logged"]).strip().lower() in {
        "yes", "true", "1"
    }

    if closure_requested and risk_band != "High":
        return RetentionRecommendation(
            subscriber_id=subscriber_id,
            risk_band=risk_band,
            recommended_action=(
                "Refer to the retention desk for an applicable offer "
                "before processing account closure."
            ),
            policy_source="cancellation_policy.txt",
        )

    user_prompt = (
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure}\n"
        f"failed_recharges_6m: {failed_count}\n"
        f"POLICY CONTEXT:\n{policy_context}"
    )

    response = chat_completion(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=300,
    )

    if not response:
        raise ValueError("The LLM returned an empty response.")

    try:
        result = json.loads(response)
        recommendation = RetentionRecommendation.model_validate(result)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"Invalid recommendation response: {exc}") from exc

    if recommendation.subscriber_id != subscriber_id:
        raise ValueError("Returned subscriber ID does not match the input.")

    if recommendation.risk_band != risk_band:
        raise ValueError("Returned risk band does not match the input.")

    if recommendation.policy_source not in {
        "retention_offers_policy.txt",
        "cancellation_policy.txt",
    }:
        raise ValueError("Returned policy source is not valid.")

    return recommendation


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading subscriber risk predictions...")
    risk_path = OUTPUT_DIR / "revenue_risk_subscribers.csv"
    risk_df = pd.read_csv(risk_path)

    print("Loading cleaned subscriber records...")
    subscriber_path = DATA_DIR / "clean_subscribers.csv"
    subscribers = pd.read_csv(subscriber_path)

    subscribers = subscribers[
        ["subscriber_id", "closure_request_logged"]
    ].drop_duplicates(subset=["subscriber_id"])

    data = risk_df.merge(
        subscribers,
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )

    data["closure_request_logged"] = (
        data["closure_request_logged"].fillna("No")
    )

    print("Counting failed recharges in the last six months...")
    failed_counts = load_failed_recharge_counts()

    policy_context = load_policy_context()
    reset_usage()

    recommendations = []
    failed_records = []

    total = len(data)
    closure_count = (
        data["closure_request_logged"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("yes")
        .sum()
    )

    subscribers_with_failures = sum(
        1 for count in failed_counts.values() if count > 0
    )

    print(f"Total subscribers: {total}")
    print(f"Closure-requested subscribers: {closure_count}")
    print(f"Subscribers with failed recharges: {subscribers_with_failures}")
    print("\nGenerating retention recommendations...")

    for index, row in data.iterrows():
        subscriber_id = str(row["subscriber_id"])
        failed_count = int(failed_counts.get(subscriber_id, 0))

        try:
            recommendation = build_recommendation(
                row=row,
                failed_count=failed_count,
                policy_context=policy_context,
            )

            record = recommendation.model_dump()
            record["failed_recharges_6m"] = failed_count
            recommendations.append(record)

        except Exception as exc:
            failed_records.append({
                "subscriber_id": subscriber_id,
                "error": str(exc),
            })

        processed = len(recommendations) + len(failed_records)
        if processed % 200 == 0 or processed == total:
            print(f"Processed {processed}/{total} subscribers")

    recommendations_df = pd.DataFrame(recommendations)
    failed_df = pd.DataFrame(
        failed_records,
        columns=["subscriber_id", "error"],
    )

    recommendations_path = OUTPUT_DIR / "retention_recommendations.csv"
    failed_path = OUTPUT_DIR / "retention_failed_records.csv"

    recommendations_df.to_csv(recommendations_path, index=False)
    failed_df.to_csv(failed_path, index=False)

    usage_path = save_usage()

    print("\nRetention recommendation generation completed!")
    print(f"Total subscribers: {total}")
    print(f"Successful recommendations: {len(recommendations_df)}")
    print(f"Failed records: {len(failed_df)}")

    if not recommendations_df.empty:
        print("\nRisk band distribution:")
        print(recommendations_df["risk_band"].value_counts().to_string())

        print("\nRecommended actions:")
        print(
            recommendations_df["recommended_action"]
            .value_counts()
            .to_string()
        )

        print("\nPolicy sources:")
        print(
            recommendations_df["policy_source"]
            .value_counts()
            .to_string()
        )

    print("\nLLM usage:")
    print(json.dumps(USAGE, indent=4))

    print("\nSaved files:")
    print(recommendations_path)
    print(failed_path)
    print(usage_path)


if __name__ == "__main__":
    main()
