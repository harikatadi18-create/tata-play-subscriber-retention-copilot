
"""Compare weak, zero-shot, and few-shot ticket classification."""

from pathlib import Path

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import mock_llm
from src.llm_client import call_llm, reset_usage, USAGE


ROOT = Path(__file__).resolve().parents[1]
TICKET_PATH = ROOT / "data" / "raw" / "tickets.csv"
EXAMPLES_PATH = ROOT / "data" / "raw" / "few_shot_examples.csv"
OUTPUT_PATH = ROOT / "outputs" / "ticket_classification.csv"


def call_prompt(prompt_value):
    """Convert LangChain messages and call the configured LLM client."""
    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    messages = [
        {
            "role": role_map[message.type],
            "content": message.content,
        }
        for message in prompt_value.to_messages()
    ]

    return call_llm(
        messages,
        temperature=0.0,
        max_tokens=100,
    )


def build_prompts(examples):
    """Build the weak, zero-shot, and few-shot classification prompts."""
    weak = ChatPromptTemplate.from_messages([
        ("system", "TICKET CLASSIFIER. Classify the ticket."),
        ("human", "{ticket}"),
    ])

    strong_system = (
        "TICKET CLASSIFIER\n"
        "You are a customer support ticket classification expert.\n"
        "Classify the customer's ticket into exactly one of these four labels:\n"
        "billing, signal, plan_change, cancellation.\n"
        "Return only the label. Do not create new labels."
    )

    zero_shot = ChatPromptTemplate.from_messages([
        ("system", strong_system),
        ("human", "{ticket}"),
    ])

    example_lines = []
    for _, row in examples.iterrows():
        example_lines.append(
            f"Ticket: {row['text']}\nLabel: {row['label']}"
        )

    few_shot_system = (
        strong_system
        + "\n\nHere are labelled examples:\n"
        + "\n\n".join(example_lines)
    )

    few_shot = ChatPromptTemplate.from_messages([
        ("system", few_shot_system),
        ("human", "{ticket}"),
    ])

    return {
        "weak": weak,
        "zero_shot": zero_shot,
        "few_shot": few_shot,
    }


def build_chain(prompt):
    """Create a LangChain prompt-to-LLM-to-string pipeline."""
    return prompt | call_prompt | StrOutputParser()


def run_experiment(name, chain, tickets):
    """Run one classification experiment with a fresh mock state."""
    mock_llm.reset()
    reset_usage()

    predictions = []

    for ticket in tickets:
        prediction = chain.invoke({"ticket": ticket})
        predictions.append(prediction.strip().lower())

    usage = USAGE.copy()

    print(f"\n{name.upper()} RESULTS")
    print(f"Tickets processed: {len(predictions)}")
    print(f"Successful LLM responses: {usage['successful_calls']}")
    print(f"Recovered rate limits: {usage['retries']}")
    print(f"Total HTTP requests: {usage['total_calls']}")

    return predictions, usage


def main():
    """Run all three classification experiments and save the comparison."""
    tickets_df = pd.read_csv(TICKET_PATH)
    examples_df = pd.read_csv(EXAMPLES_PATH)

    readable = tickets_df[
        tickets_df["text"].fillna("").str.strip() != "..."
    ].copy()

    readable["text"] = readable["text"].fillna("").astype(str)

    prompts = build_prompts(examples_df)

    predictions = {}
    experiment_usage = {}

    for name, prompt in prompts.items():
        chain = build_chain(prompt)

        predictions[name], experiment_usage[name] = run_experiment(
            name,
            chain,
            readable["text"].tolist(),
        )

    output = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": predictions["zero_shot"],
        "few_shot": predictions["few_shot"],
    })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)


    print("\nCLASSIFICATION ACCURACY")

    for name in ("weak", "zero_shot", "few_shot"):
        actual = readable["true_category"].tolist()

        correct = [
            predicted == expected
            for predicted, expected in zip(
                predictions[name], actual
            )
        ]

        valid_labels = sum(
            predicted in {
                "billing",
                "signal",
                "plan_change",
                "cancellation",
            }
            for predicted in predictions[name]
        )

        total_correct = sum(correct)
        accuracy = total_correct / len(actual) * 100

        print(
            f"{name}: {total_correct}/{len(actual)} correct "
            f"({accuracy:.2f}%), "
            f"{valid_labels}/{len(actual)} valid labels"
        )

    print(f"\nSaved: {OUTPUT_PATH}")



if __name__ == "__main__":
    main()
