from functools import lru_cache

from .rag_engine import PolicyRAG


@lru_cache(maxsize=1)
def get_copilot():
    copilot = PolicyRAG()
    copilot.load_documents()
    return copilot


def answer_policy_question(question: str) -> dict:
    if not question or not question.strip():
        return {
            "answer": "Please enter a question.",
            "sources": [],
            "supported": False
        }

    return get_copilot().answer_question(question)