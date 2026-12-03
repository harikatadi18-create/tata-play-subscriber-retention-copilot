import re
import pandas as pd
import mock_llm
from pathlib import Path

policy_dir = Path("data/policies")
df = pd.read_csv("data/raw/policy_eval.csv").fillna("")

stop_words = set(mock_llm.STOP)

def tokenize(text):
    """Extract lowercase words and remove the mock LLM stop words."""
    return set(re.findall(r"[a-z]+", text.lower())) - stop_words

policies = {}

for path in sorted(policy_dir.glob("*.txt")):
    policies[path.name] = tokenize(path.read_text(encoding="utf-8"))

correct = 0

print("\nKEYWORD BASELINE RESULTS")
print("=" * 75)

for _, row in df.iterrows():
    question = row["question"]
    expected = row["expected_file"]

    question_words = tokenize(question)

    scores = {
        filename: len(question_words & words)
        for filename, words in policies.items()
    }

    # Highest score wins; alphabetical order breaks ties.
    predicted = sorted(
        scores,
        key=lambda filename: (-scores[filename], filename)
    )[0]

    if expected:
        is_correct = predicted == expected
        correct += int(is_correct)
        print(
            f"Expected: {expected} | "
            f"Predicted: {predicted} | "
            f"Score: {scores[predicted]} | "
            f"Correct: {is_correct}"
        )

print("\nSUMMARY")
print("Keyword baseline top-1:", correct, "/ 12")