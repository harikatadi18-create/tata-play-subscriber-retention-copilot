"""Generate policy-grounded retention briefs for priority subscribers."""

import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
from src.llm_client import call_llm, reset_usage, save_usage
from src.rag_engine import PolicyRAG
from src.train_churn import FEATURES


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "tataplay.db"
PRIORITY_PATH = ROOT / "outputs" / "retention_priority.csv"
FEATURES_PATH = ROOT / "data" / "processed" / "subscriber_features.csv"
SEGMENTS_PATH = ROOT / "outputs" / "segments.csv"
MODEL_PATH = ROOT / "outputs" / "churn_model.joblib"
OUTPUT_PATH = ROOT / "outputs" / "retention_briefs.jsonl"

AS_OF_DATE = "2026-03-31"
WINDOW_START = "2025-10-01"


class RetentionBrief(BaseModel):
    """Validated retention recommendation returned by the LLM."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def get_sql_facts(subscriber_id):
    """Read subscriber tenure and six-month recharge facts from SQLite."""

    query = """
        SELECT
            s.tenure_months,
            COALESCE(SUM(CASE WHEN r.status = 'success' THEN 1 ELSE 0 END), 0)
                AS n_success_6m,
            COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0)
                AS n_failed_6m,
            MAX(CASE WHEN r.status = 'success' THEN r.recharge_date END)
                AS last_success_date
        FROM subscribers AS s
        LEFT JOIN recharges AS r
            ON s.subscriber_id = r.subscriber_id
            AND r.recharge_date >= ?
            AND r.recharge_date <= ?
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
    """

    with sqlite3.connect(DB_PATH) as connection:
        row = connection.execute(
            query, (WINDOW_START, AS_OF_DATE, subscriber_id)
        ).fetchone()

    if row is None:
        raise ValueError(f"Subscriber not found in database: {subscriber_id}")

    tenure, success, failed, last_success = row

    recency = np.nan
    if last_success:
        with sqlite3.connect(DB_PATH) as connection:
            result = connection.execute(
                "SELECT CAST(julianday(?) - julianday(?) AS INTEGER)",
                (AS_OF_DATE, last_success),
            ).fetchone()
        recency = result[0]

    return {
        "tenure_months": int(tenure or 0),
        "n_success_6m": int(success or 0),
        "n_failed_6m": int(failed or 0),
        "recency_days": recency if recency is not None else np.nan,
    }


def build_feature_row(subscriber_id, feature_table, sql_facts):
    """Build a model input using Part B features and SQL recharge facts."""

    matches = feature_table.loc[
        feature_table["subscriber_id"] == subscriber_id
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one Part B feature row for {subscriber_id}; "
            f"found {len(matches)}"
        )

    row = matches.iloc[0].copy()

    for column, value in sql_facts.items():
        row[column] = value

    model_row = pd.DataFrame([row[FEATURES].to_dict()], columns=FEATURES)
    return model_row


def build_brief(subscriber_id, priority, feature_table, segments, model, rag):
    """Generate and validate one subscriber's policy-grounded retention brief."""

    priority_matches = priority.loc[
        priority["subscriber_id"] == subscriber_id
    ]
    if len(priority_matches) != 1:
        raise ValueError(f"Expected one priority row for {subscriber_id}")

    sql_facts = get_sql_facts(subscriber_id)
    model_row = build_feature_row(subscriber_id, feature_table, sql_facts)

    probability = float(model.predict_proba(model_row)[0, 1])
    stored_probability = float(
        priority_matches.iloc[0]["churn_probability"]
    )

    if f"{probability:.4f}" != f"{stored_probability:.4f}":
        raise ValueError(
            f"Churn score mismatch for {subscriber_id}: "
            f"model={probability:.6f}, stored={stored_probability:.6f}"
        )

    if probability >= 0.40:
        risk_band = "High"
    elif probability >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    segment_matches = segments.loc[
        segments["subscriber_id"] == subscriber_id
    ]
    if len(segment_matches) != 1:
        raise ValueError(f"Expected one segment row for {subscriber_id}")

    segment = str(segment_matches.iloc[0]["segment_name"])
    tenure = sql_facts["tenure_months"]
    failed = sql_facts["n_failed_6m"]

    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure} months tenure and {failed} failed recharges"
    )
    retrieved = rag.retrieve(query, k=3)

    if len(retrieved) != 3:
        raise ValueError(
            f"Expected three policy chunks for {subscriber_id}; "
            f"received {len(retrieved)}"
        )

    policy_context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}" for item in retrieved
    )

    user_content = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure)}\n"
        f"failed_recharges_6m: {int(failed)}\n"
        f"segment: {segment}\n\n"
        "POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    system_content = (
        "RETENTION BRIEF. Return exactly one JSON object and no extra prose. "
        "Use only the supplied policy context. Do not invent an offer or "
        "policy source. Follow the retention policy rules.\n\n"
        + parser.get_format_instructions()
    )

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]

    last_error = None

    for attempt in range(1, 4):
        raw = call_llm(messages, temperature=0.0, max_tokens=300)

        try:
            brief = parser.parse(raw)

            if brief.subscriber_id != subscriber_id:
                raise ValueError("Returned subscriber_id does not match.")

            if brief.risk_band != risk_band:
                raise ValueError("Returned risk_band does not match.")

            retrieved_sources = {item["source"] for item in retrieved}
            if brief.policy_source not in retrieved_sources:
                raise ValueError(
                    "Returned policy_source was not in retrieved context."
                )

            return {
                "subscriber_id": subscriber_id,
                "status": "valid",
                "attempts": attempt,
                "facts": {
                    "churn_probability": round(probability, 6),
                    "risk_band": risk_band,
                    "tenure_months": int(tenure),
                    "failed_recharges_6m": int(failed),
                    "n_success_6m": int(sql_facts["n_success_6m"]),
                    "recency_days": (
                        None if pd.isna(sql_facts["recency_days"])
                        else int(sql_facts["recency_days"])
                    ),
                    "segment": segment,
                },
                "brief": brief.model_dump(),
            }

        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    user_content
                    + "\n\nVALIDATION ERROR: "
                    + last_error
                    + "\nReturn a corrected JSON object."
                ),
            })

    return {
        "subscriber_id": subscriber_id,
        "status": "manual_review",
        "attempts": 3,
        "error": last_error,
        "facts": {
            "risk_band": risk_band,
            "tenure_months": int(tenure),
            "failed_recharges_6m": int(failed),
            "segment": segment,
        },
        "brief": None,
    }


def main():
    """Generate JSONL retention briefs for all priority subscribers."""

    priority = pd.read_csv(PRIORITY_PATH)
    feature_table = pd.read_csv(FEATURES_PATH)
    segments = pd.read_csv(SEGMENTS_PATH)
    model = joblib.load(MODEL_PATH)

    rag = PolicyRAG()
    rag.load_documents()

    mock_llm.reset()
    reset_usage()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results = []

    for subscriber_id in priority["subscriber_id"].astype(str):
        result = build_brief(
            subscriber_id,
            priority,
            feature_table,
            segments,
            model,
            rag,
        )
        results.append(result)
        print(
            subscriber_id,
            result["status"],
            "attempts:",
            result["attempts"],
        )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    save_usage()

    valid = [item for item in results if item["status"] == "valid"]
    print("\nTotal subscribers:", len(results))
    print("Valid briefs:", len(valid))
    print("Manual review:", len(results) - len(valid))

    if valid:
        print(
            "\nRisk bands:",
            pd.Series(
                [item["brief"]["risk_band"] for item in valid]
            ).value_counts().to_dict(),
        )
        print(
            "Actions:",
            pd.Series(
                [item["brief"]["recommended_action"] for item in valid]
            ).value_counts().to_dict(),
        )

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
