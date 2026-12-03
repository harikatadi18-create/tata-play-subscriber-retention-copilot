
import pandas as pd

from src.rag_engine import PolicyRAG


rag = PolicyRAG()
rag.load_documents()

df = pd.read_csv("data/raw/policy_eval.csv").fillna("")

print("\nQUESTION RETRIEVAL RESULTS")
print("=" * 90)

top3_correct = 0
top1_correct = 0

for index, row in df.iterrows():
    results = rag.retrieve(row["question"], k=3)

    expected = row["expected_file"]

    print("\nQuestion:", row["question"])
    print("Expected:", expected or "UNANSWERABLE")

    if not results:
        print("No results returned.")
        continue

    print(
        "Top 1:",
        results[0]["source"],
        f"({results[0]['similarity']:.3f})"
    )

    print(
        "Top 3:",
        [
            (item["source"], round(item["similarity"], 3))
            for item in results
        ]
    )

    if expected:
        top1 = results[0]["source"] == expected
        top3 = any(
            item["source"] == expected
            for item in results
        )

        top1_correct += int(top1)
        top3_correct += int(top3)

        print("Top 1 correct:", top1)
        print("Top 3 correct:", top3)
    else:
        print("Unanswerable top similarity:", results[0]["similarity"])

print("\nSUMMARY")
print("Answerable questions:", 12)
print("Top 1 correct:", top1_correct, "/ 12")
print("Top 3 correct:", top3_correct, "/ 12")
