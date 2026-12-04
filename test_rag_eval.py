"""Generate the rubric-required 16-question RAG evaluation CSV."""

import os
from pathlib import Path

import pandas as pd

# Keep this evaluation reproducible and offline.
os.environ["LLM_MODE"] = "mock"

from src.rag_engine import PolicyRAG
from src.llm_client import call_llm, reset_usage


ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_FILE = ROOT / "outputs" / "rag_eval.csv"


def main():
    """Evaluate retrieval, grounded answers and ungrounded answers."""

    questions = pd.read_csv(INPUT_FILE).fillna("")

    rag = PolicyRAG(chunk_size=400, overlap=60)
    rag.load_documents()

    reset_usage()
    results = []

    print("\nRAG EVALUATION")
    print("=" * 70)

    for index, row in questions.iterrows():
        question = str(row["question"]).strip()
        expected_file = str(row["expected_file"]).strip()

        # Retrieve the top three policy chunks.
        retrieved = rag.retrieve(question, k=3)

        top1_source = (
            retrieved[0]["source"] if retrieved else ""
        )

        top1_similarity = (
            retrieved[0]["similarity"] if retrieved else None
        )

        hit_at_3 = (
            any(item["source"] == expected_file for item in retrieved)
            if expected_file else False
        )

        # Obtain the normal policy-grounded answer.
        grounded_result = rag.answer_question(question)
        grounded_answer = grounded_result["answer"]

        # Deliberately remove policy context to test unsupported generation.
        ungrounded_answer = call_llm(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "POLICY ASSISTANT. Answer the question directly. "
                        "No policy documents are provided."
                    ),
                },
                {
                    "role": "user",
                    "content": question,
                },
            ],
            temperature=0.0,
            max_tokens=300,
        )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer,
        })

        print(f"\nQuestion {index + 1}/{len(questions)}")
        print("Top-1 source:", top1_source)
        print(
            "Top-1 similarity:",
            round(top1_similarity, 4)
            if top1_similarity is not None else "N/A"
        )
        print("Hit at 3:", hit_at_3)
        print("Grounded:", grounded_answer)
        print("Ungrounded:", ungrounded_answer)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 70)
    print("RAG EVALUATION COMPLETE")
    print("Total questions:", len(results_df))
    print("Answerable questions:", int((questions["expected_file"] != "").sum()))
    print("Unanswerable questions:", int((questions["expected_file"] == "").sum()))
    print("Hit at 3:", int(results_df["hit_at_3"].sum()))
    print("CSV saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
