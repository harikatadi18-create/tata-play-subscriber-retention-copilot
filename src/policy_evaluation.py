
from pathlib import Path
import json
import re

import pandas as pd

from src.rag_engine import PolicyRAG


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_DIR = ROOT / "outputs"


def normalize_text(text):
    """Normalize text for flexible fact comparison."""
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def evaluate_policy_assistant():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load evaluation questions.
    evaluation_data = pd.read_csv(INPUT_FILE)

    # Initialize RAG system.
    rag = PolicyRAG()
    rag.load_documents()

    results = []

    print("\nStarting policy evaluation...")
    print("Total questions:", len(evaluation_data))

    for index, row in evaluation_data.iterrows():

        question = str(row["question"])

        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        print(f"\nEvaluating question {index + 1}...")

        # Ask the policy assistant.
        response = rag.answer_question(question)

        answer = response["answer"]
        sources = response["sources"]
        supported = response["supported"]

        # Determine whether this question should be answerable.
        is_answerable = (
            pd.notna(expected_file)
            and pd.notna(expected_fact)
        )

        if is_answerable:

            # Check whether the expected policy document was cited.
            source_correct = expected_file in sources

            # Check whether the expected fact appears in the answer.
            fact_correct = (
                normalize_text(expected_fact)
                in normalize_text(answer)
            )

            # Answer is correct only if both checks pass.
            is_correct = (
                supported
                and source_correct
                and fact_correct
            )

        else:

            # Unsupported questions must be rejected.
            source_correct = not sources
            fact_correct = not supported

            is_correct = not supported

        results.append({

            "question": question,

            "expected_file": (
                expected_file
                if pd.notna(expected_file) else ""
            ),

            "expected_fact": (
                expected_fact
                if pd.notna(expected_fact) else ""
            ),

            "generated_answer": answer,

            "predicted_sources": ", ".join(sources),

            "expected_answerable": is_answerable,

            "predicted_supported": supported,

            "source_correct": source_correct,

            "fact_correct": fact_correct,

            "is_correct": is_correct

        })

        print("Answer:", answer)
        print("Supported:", supported)
        print("Correct:", is_correct)

    # Convert results into a DataFrame.
    results_df = pd.DataFrame(results)

    # Save detailed evaluation results.
    results_path = OUTPUT_DIR / "policy_evaluation_results.csv"

    results_df.to_csv(
        results_path,
        index=False
    )

    # Calculate evaluation metrics.
    total_questions = len(results_df)

    correct_answers = int(
        results_df["is_correct"].sum()
    )

    answerable_results = results_df[
        results_df["expected_answerable"]
    ]

    unsupported_results = results_df[
        ~results_df["expected_answerable"]
    ]

    answerable_accuracy = (
        float(answerable_results["is_correct"].mean())
        if len(answerable_results) else 0.0
    )

    unsupported_rejection_accuracy = (
        float(
            (
                ~unsupported_results["predicted_supported"]
            ).mean()
        )
        if len(unsupported_results) else 0.0
    )

    overall_accuracy = (
        correct_answers / total_questions
        if total_questions else 0.0
    )

    summary = {

        "total_questions": total_questions,

        "correct_questions": correct_answers,

        "incorrect_questions": (
            total_questions - correct_answers
        ),

        "overall_accuracy": round(
            overall_accuracy, 4
        ),

        "answerable_questions": len(answerable_results),

        "answerable_accuracy": round(
            answerable_accuracy, 4
        ),

        "unsupported_questions": len(unsupported_results),

        "unsupported_rejection_accuracy": round(
            unsupported_rejection_accuracy, 4
        )

    }

    # Save evaluation summary.
    summary_path = OUTPUT_DIR / "policy_evaluation_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # Display final report.
    print("\n" + "=" * 60)
    print("POLICY ASSISTANT EVALUATION REPORT")
    print("=" * 60)

    for metric, value in summary.items():
        print(f"{metric}: {value}")

    print("\nDetailed results saved:", results_path)
    print("Summary saved:", summary_path)


if __name__ == "__main__":
    evaluate_policy_assistant()
