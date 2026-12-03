"""Ticket classification and structured information extraction."""

from pathlib import Path
import json

import pandas as pd
from pydantic import ValidationError

from src.llm_client import (
    chat_completion,
    reset_usage,
    save_usage,
)
from src.schemas import TicketExtraction, TicketClassification


ROOT = Path(__file__).resolve().parents[1]

TICKET_PATH = ROOT / "data" / "raw" / "tickets.csv"
EXAMPLES_PATH = ROOT / "data" / "raw" / "few_shot_examples.csv"
OUTPUT_DIR = ROOT / "outputs"


def build_classifier_prompt(examples):
    """Build a few-shot classification prompt from labelled examples."""
    prompt = """
You are a customer support ticket classifier.
TICKET CLASSIFIER

Classify tickets into exactly one category:
billing, signal, plan_change, cancellation.

Return only the label.
"""

    for _, row in examples.iterrows():
        prompt += (
            f"\nTicket: {row['text']}\n"
            f"Label: {row['label']}\n"
        )

    return prompt


def classify_ticket(ticket_text, system_prompt):
    """Classify one ticket and validate the predicted category."""
    response = chat_completion(
        system_prompt,
        ticket_text,
        max_tokens=100,
    )

    if not response:
        return None

    category = response.strip().lower()

    try:
        return TicketClassification(
            category=category,
            explanation=(
                "Classification generated using few-shot examples."
            ),
        )

    except ValidationError:
        return None


def extract_ticket(ticket_text, max_retries=3):
    """Extract ticket fields and retry invalid structured responses."""
    if not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(
            "max_retries must be a non-negative integer."
        )

    system_prompt = """
You are a structured ticket information extractor.
TICKET EXTRACTOR

Extract these four fields:
subscriber_id, category, urgency, wants_refund.

Return valid JSON only, without Markdown or explanations.

Rules:
- subscriber_id must be a string or null.
- category must be billing, signal, plan_change or cancellation.
- urgency must be an integer between 1 and 5.
- wants_refund must be true or false.
- Do not include additional fields.
"""

    conversation = [
        {
            "role": "user",
            "content": ticket_text,
        }
    ]

    for attempt in range(max_retries + 1):
        response = chat_completion(
            system_prompt,
            max_tokens=200,
            conversation_messages=conversation,
        )

        if not response:
            if attempt < max_retries:
                conversation.append({
                    "role": "user",
                    "content": (
                        "VALIDATION ERROR: The previous request "
                        "failed. Return the corrected JSON object."
                    ),
                })
            continue

        try:
            data = json.loads(response)

            return TicketExtraction.model_validate(data)

        except (json.JSONDecodeError, ValidationError) as exc:
            if attempt < max_retries:
                conversation.append({
                    "role": "user",
                    "content": (
                        "VALIDATION ERROR: "
                        f"{exc}. Return corrected valid JSON only."
                    ),
                })

    return None


def main():
    """Process all tickets and save predictions, extractions and usage."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading support tickets...")

    tickets = pd.read_csv(TICKET_PATH)
    examples = pd.read_csv(EXAMPLES_PATH)

    classifier_prompt = build_classifier_prompt(examples)

    reset_usage()

    results = []

    print("Processing tickets...")

    for index, row in tickets.iterrows():
        ticket_text = str(row["text"])

        classification = classify_ticket(
            ticket_text,
            classifier_prompt,
        )

        extraction = extract_ticket(ticket_text)

        results.append({
            "ticket_id": row["ticket_id"],
            "subscriber_id": (
                extraction.subscriber_id if extraction else None
            ),
            "ticket_text": ticket_text,
            "true_category": row["true_category"],
            "predicted_category": (
                classification.category if classification else None
            ),
            "classification_explanation": (
                classification.explanation if classification else None
            ),
            "extracted_category": (
                extraction.category if extraction else None
            ),
            "urgency": extraction.urgency if extraction else None,
            "wants_refund": (
                extraction.wants_refund if extraction else None
            ),
            "extraction_valid": extraction is not None,
        })

        if (index + 1) % 25 == 0:
            print(
                f"Processed {index + 1}/{len(tickets)} tickets"
            )

    result_df = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "processed_tickets.csv"
    result_df.to_csv(output_path, index=False)

    usage_path = save_usage()

    print("\nTicket processing completed!")
    print("Total tickets:", len(result_df))

    print(
        "Valid extractions:",
        int(result_df["extraction_valid"].sum()),
    )

    print(
        "Failed extractions:",
        int((~result_df["extraction_valid"]).sum()),
    )

    valid = result_df.dropna(subset=["predicted_category"])

    if not valid.empty:
        accuracy = (
            valid["true_category"] == valid["predicted_category"]
        ).mean()

        print(
            "Classification accuracy:",
            round(float(accuracy), 4),
        )

    print("Saved:", output_path)
    print("Saved:", usage_path)


if __name__ == "__main__":
    main()
