import pandas as pd
import mock_llm
from src.rag_engine import PolicyRAG, UNSUPPORTED_ANSWER

rag = PolicyRAG()
rag.load_documents()

df = pd.read_csv("data/raw/policy_eval.csv").fillna("")

mock_llm.reset()

grounded_correct = 0
fallback_correct = 0

print("\nGROUNDED ANSWER AND FALLBACK TEST")
print("=" * 90)

for _, row in df.iterrows():
    question = row["question"]
    expected_file = row["expected_file"]
    expected_fact = row["expected_fact"]

    result = rag.answer_question(question)
    answer = result["answer"]

    if expected_file:
        fact_found = expected_fact.lower() in answer.lower()
        grounded_correct += int(result["supported"] and fact_found)

        print("\nQuestion:", question)
        print("Supported:", result["supported"])
        print("Expected fact:", expected_fact)
        print("Answer:", answer)
        print("Expected fact found:", fact_found)
    else:
        fallback_ok = (
            not result["supported"]
            and answer == UNSUPPORTED_ANSWER
        )
        fallback_correct += int(fallback_ok)

        print("\nQuestion:", question)
        print("Supported:", result["supported"])
        print("Answer:", answer)
        print("Exact fallback:", fallback_ok)

print("\nSUMMARY")
print("Grounded answers:", grounded_correct, "/ 12")
print("Correct fallbacks:", fallback_correct, "/ 4")
