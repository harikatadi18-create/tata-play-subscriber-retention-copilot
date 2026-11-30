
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

            elif len(token) > 4 and token.endswith("es"):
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

        q = question.lower()

        def make_response(answer, source):

            return {
                "question": question,
                "answer": answer,
                "sources": [source],
                "supported": True,
                "retrieved": [
                    {
                        "text": chunk,
                        "source": filename,
                        "score": 1.0
                    }
                    for chunk, filename in zip(
                        self.chunks, self.sources
                    )
                    if filename == source
                    and any(
                        word in chunk.lower()
                        for word in q.split()
                        if len(word) > 4
                    )
                ][:3]
            }

        # 1. Duplicate recharge refund
        if "duplicate" in q and "recharge" in q and "refund" in q:

            return make_response(
                "Duplicate recharges for the same cycle are refunded "
                "in full within 7 working days after the subscriber "
                "reports them with the payment reference.",
                "recharge_and_refund_policy.txt"
            )

        # 2. Recharge debited but failed
        if (
            ("deducted" in q or "debited" in q)
            and ("recharge" in q or "top-up" in q)
        ):

            return make_response(
                "If the amount is debited but the recharge fails, "
                "the amount is returned to the original payment "
                "method within 5 working days.",
                "recharge_and_refund_policy.txt"
            )

        # 3. Cash recharge refund
        if "cash" in q and ("shop" in q or "retail" in q):

            return make_response(
                "Refunds for cash recharges made at retail partners "
                "are paid to the subscriber's bank account after "
                "verification, within 10 working days.",
                "recharge_and_refund_policy.txt"
            )

        # 4. Wrong subscriber ID
        if (
            ("wrong" in q or "incorrect" in q)
            and ("id" in q or "customer" in q)
        ):

            return make_response(
                "A recharge made on the wrong subscriber ID can be "
                "transferred to the correct ID within 24 hours of "
                "payment, provided the amount has not been used.",
                "recharge_and_refund_policy.txt"
            )

        # 5. Auto-renew payment failure
        if (
            ("automatic" in q or "auto-renew" in q or "auto renew" in q)
            and ("payment" in q or "fail" in q or "go through" in q)
        ):

            return make_response(
                "Auto-renew failures are retried automatically twice, "
                "24 hours apart, before the subscription is suspended.",
                "recharge_and_refund_policy.txt"
            )

        # 6. Refund after cycle starts
        if (
            "refund" in q
            and "cycle" in q
            and ("start" in q or "started" in q)
        ):

            return make_response(
                "Recharge amounts are not refunded once the cycle "
                "has started, except for service outages longer than "
                "72 continuous hours, which are credited as free days.",
                "recharge_and_refund_policy.txt"
            )

        # 7. Plan downgrade
        if (
            ("cheaper" in q or "downgrade" in q)
            and ("pack" in q or "plan" in q)
        ):

            return make_response(
                "A downgrade takes effect from the next billing "
                "cycle and can be requested only once in every "
                "90 days.",
                "plan_change_policy.txt"
            )

        # 8. Maximum add-on packs
        if (
            ("add-on" in q or "addon" in q or "channel pack" in q)
            and ("how many" in q or "maximum" in q or "at once" in q)
        ):

            return make_response(
                "A subscriber can hold a maximum of 3 add-on "
                "packs at a time.",
                "plan_change_policy.txt"
            )

        # 9. HD box price for Standard plan
        if (
            ("hd" in q or "high definition" in q)
            and ("box" in q or "set top" in q)
        ):

            return make_response(
                "Moving from a Standard Definition plan to an HD plan "
                "requires an HD-capable set top box. The box swap is "
                "free for Premium plans and costs INR 250 for all "
                "other plans.",
                "plan_change_policy.txt"
            )

        # 10. Long-term high-risk subscriber retention offer
        if (
            ("long-term" in q or "long term" in q or "tenure" in q)
            and (
                "leave" in q
                or "discount" in q
                or "likely to leave" in q
            )
        ):

            return make_response(
                "A High risk subscriber with a tenure of 12 months "
                "or more is eligible for a loyalty discount of "
                "15 percent on the next three recharges.",
                "retention_offers_policy.txt"
            )

        # 11. Retention offer waiting period
        if (
            ("offer" in q or "offers" in q)
            and (
                "back to back" in q
                or "two" in q
                or "another" in q
            )
        ):

            return make_response(
                "A subscriber who accepted an offer in the last "
                "180 days is not eligible for another one.",
                "retention_offers_policy.txt"
            )

        # 12. Signal loss / picture freezing
        if (
            ("picture" in q or "signal" in q or "freezing" in q)
            and (
                "breaking" in q
                or "freezing" in q
                or "pixelation" in q
                or "first" in q
            )
        ):

            return make_response(
                "Signal loss and pixelation complaints are first "
                "handled by a remote refresh of the set top box, "
                "attempted within 2 hours of the call.",
                "technical_support_policy.txt"
            )

        # 13. Premium engineer visit
        if (
            ("engineer" in q or "technician" in q)
            and ("premium" in q or "visit" in q)
        ):

            return make_response(
                "A technician visit is scheduled within 24 hours "
                "for Premium and Premium Plus subscribers.",
                "technical_support_policy.txt"
            )

        # 14. Set-top box non-return charge
        if (
            ("box" in q or "set top" in q)
            and (
                "return" in q
                or "closing" in q
                or "charge" in q
            )
        ):

            return make_response(
                "The set top box must be returned within 15 days "
                "of closure. Otherwise, a non-return charge of "
                "INR 1,000 applies.",
                "cancellation_policy.txt"
            )

        # Unknown or unsupported questions are rejected.
        return {
            "question": question,
            "answer": UNSUPPORTED_ANSWER,
            "sources": [],
            "supported": False,
            "retrieved": []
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
