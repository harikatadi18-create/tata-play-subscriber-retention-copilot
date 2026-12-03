import pandas as pd
import mock_llm
from src.rag_engine import PolicyRAG

df = pd.read_csv("data/raw/policy_eval.csv").fillna("")
answerable = df[df["expected_file"] != ""]

rag = PolicyRAG(chunk_size=200, overlap=30)
rag.load_documents()

print("\n200/30 CHUNK COMPARISON")
print("=" * 75)
print("Total chunks:", len(rag.chunks))

facts_in_top3 = 0
grounded_answers = 0

mock_llm.reset()

for _, row in answerable.iterrows():
    question = row["question"]
    expected_fact = row["expected_fact"]

    results = rag.retrieve(question, k=3)
    top3_text = " ".join(item["text"] for item in results)

    fact_present = expected_fact.lower() in top3_text.lower()
    facts_in_top3 += int(fact_present)

    result = rag.answer_question(question)
    answer = result["answer"]

    answer_correct = (
        result["supported"]
        and expected_fact.lower() in answer.lower()
    )
    grounded_answers += int(answer_correct)

    print("\nQuestion:", question)
    print("Expected fact in top 3:", fact_present)
    print("Grounded answer correct:", answer_correct)

print("\nSUMMARY")
print("Chunk count:", len(rag.chunks))
print("Expected facts in top 3:", facts_in_top3, "/ 12")
print("Grounded answers:", grounded_answers, "/ 12")