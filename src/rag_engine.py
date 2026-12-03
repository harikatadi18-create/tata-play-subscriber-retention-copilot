from pathlib import Path
import re

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS
)
from sklearn.metrics.pairwise import cosine_similarity

from src.llm_client import chat_completion


ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "policies"
OUTPUT_DIR = ROOT / "outputs"

UNSUPPORTED_ANSWER = (
    "I don't have enough information to answer that."
)


class PolicyRAG:

    def __init__(self):
        self.chunks = []
        self.sources = []
        self.matrix = None

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

    def load_documents(self):

        print("Loading policy documents...")

        self.chunks = []
        self.sources = []

        for path in sorted(POLICY_DIR.glob("*.txt")):

            text = path.read_text(encoding="utf-8")

            sentences = re.split(r"(?<=[.!?])\s+", text)

            for sentence in sentences:

                sentence = sentence.strip()

                # Ignore short document headings.
                if len(sentence.split()) < 7:
                    continue

                self.chunks.append(sentence)
                self.sources.append(path.name)

        if not self.chunks:
            raise ValueError("No policy content found.")

        self.matrix = self.vectorizer.fit_transform(self.chunks)

        print(
            "Loaded documents:",
            len(list(POLICY_DIR.glob("*.txt")))
        )

        print("Indexed policy passages:", len(self.chunks))

    def normalize_tokens(self, text):

        tokens = re.findall(r"[a-z]+", text.lower())

        normalized = []

        for token in tokens:

            if token in ENGLISH_STOP_WORDS:
                continue

            if len(token) > 5 and token.endswith("ing"):
                token = token[:-3]

            elif len(token) > 4 and token.endswith("ed"):
                token = token[:-2]

            elif len(token) > 5 and token.endswith(("ches", "shes", "xes", "zes", "sses")):
                token = token[:-2]

            elif len(token) > 3 and token.endswith("s"):
                token = token[:-1]

            normalized.append(token)

        return set(normalized)

    def retrieve(self, question, top_k=3):

        if self.matrix is None:
            raise RuntimeError(
                "Load documents before retrieval."
            )

        query_vector = self.vectorizer.transform([question])

        cosine_scores = cosine_similarity(
            query_vector,
            self.matrix
        ).flatten()

        query_terms = self.normalize_tokens(question)

        if not query_terms:
            return []

        ranked_results = []

        for index, cosine_score in enumerate(cosine_scores):

            passage_terms = self.normalize_tokens(
                self.chunks[index]
            )

            matched_terms = query_terms.intersection(
                passage_terms
            )

            # Avoid confusing cycle-start refund rules
            # with duplicate-recharge refund rules.
            if (
                "cycle" in query_terms
                and "start" in query_terms
                and not (
                    "cycle" in passage_terms
                    and "start" in passage_terms
                )
            ):
                continue

            coverage = (
                len(matched_terms) / len(query_terms)
            )

            # Require at least half of the meaningful
            # question terms to match the passage.
            if coverage < 0.50:
                continue

            combined_score = (
                0.55 * float(cosine_score)
                + 0.45 * coverage
            )

            ranked_results.append({
                "text": self.chunks[index],
                "source": self.sources[index],
                "score": combined_score,
                "coverage": coverage
            })

        ranked_results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked_results[:top_k]

    
    
    
    def answer_question(self, question):
        """Answer policy questions using retrieved policy context."""

        if not isinstance(question, str) or not question.strip():
            return {
                "question": question,
                "answer": UNSUPPORTED_ANSWER,
                "sources": [],
                "supported": False,
                "retrieved": []
            }

        if self.matrix is None:
            raise RuntimeError("Load documents before answering questions.")

        results = self.retrieve(question, top_k=1)

        if not results:
            return {
                "question": question,
                "answer": UNSUPPORTED_ANSWER,
                "sources": [],
                "supported": False,
                "retrieved": []
            }

        context_parts = []

        for item in results:
            context_parts.append(
                f"[{item['source']}] {item['text']}"
            )

        context = "\n".join(context_parts)

        system_prompt = """
You are a POLICY ASSISTANT.

Answer the user's question using ONLY the information
provided in the context.

Do not use outside knowledge.
Do not invent policy details.
If the context does not contain enough information,
reply exactly:
I don't have enough information to answer that.
"""

        user_prompt = (
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION:\n{question}"
        )

        answer = chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=300
        )

        if not answer:
            answer = UNSUPPORTED_ANSWER

        # Accept only an answer that exactly matches a retrieved passage.
        supported = any(
            answer.strip() == item["text"].strip()
            for item in results
        )

        if not supported:
            answer = UNSUPPORTED_ANSWER

        return {
            "question": question,
            "answer": answer,
            "sources": (
                list(dict.fromkeys(
                    item["source"] for item in results
                ))
                if supported else []
            ),
            "supported": supported,
            "retrieved": results
        }


def main():

    rag = PolicyRAG()
    rag.load_documents()

    questions = [
        "What happens if the amount is debited but recharge fails?",

        "How long does a duplicate recharge refund take?",

        "What loyalty offer is available for a high risk subscriber with 12 months tenure?",

        "Can a subscriber get a refund after the cycle starts?",

        "What is the refund processing fee for international transfers?"
    ]

    for question in questions:

        result = rag.answer_question(question)

        print("\n" + "=" * 65)

        print("Question:", question)

        print("Answer:", result["answer"])

        print("Supported:", result["supported"])

        print("Sources:", result["sources"])

        if result["retrieved"]:
            print("Retrieved passages:")

            for item in result["retrieved"]:
                print(
                    f"  Score: {item['score']:.3f} | "
                    f"{item['source']}"
                )


if __name__ == "__main__":
    main()




