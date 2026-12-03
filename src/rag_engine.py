
"""Embedding-based policy retrieval and grounded policy answering."""

from pathlib import Path
import re

import chromadb
from chromadb.utils import embedding_functions

from src.llm_client import call_llm


ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "policies"

UNSUPPORTED_ANSWER = (
    "I don't have enough information to answer that."
)



def chunk_text(text, size=400, overlap=60):
    """Split text into fixed-size overlapping character chunks."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0.")

    chunks = []
    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + size]

        if chunk:
            chunks.append(chunk)

        start += size - overlap

    return chunks


class PolicyRAG:
    """Retrieve policy passages with ChromaDB and answer using grounded context."""

    def __init__(self, chunk_size=400, overlap=60):
        """Initialize an in-memory cosine-similarity collection."""
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks = []
        self.sources = []
        self.client = chromadb.Client()

        self.embedding_function = (
            embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        )

        collection_name = (
            f"tata_policy_{chunk_size}_{overlap}"
        )

        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass

        self.collection = self.client.create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    def load_documents(self):
        """Load policy files, create chunks and index them in ChromaDB."""
        self.chunks = []
        self.sources = []

        documents = sorted(POLICY_DIR.glob("*.txt"))

        if not documents:
            raise FileNotFoundError(
                f"No policy files found in {POLICY_DIR}"
            )

        ids = []
        metadatas = []

        for path in documents:
            text = path.read_text(encoding="utf-8")
            file_chunks = chunk_text(
                text,
                size=self.chunk_size,
                overlap=self.overlap,
            )

            for chunk_number, chunk in enumerate(file_chunks):
                self.chunks.append(chunk)
                self.sources.append(path.name)
                ids.append(f"{path.stem}_{chunk_number}")
                metadatas.append({
                    "source": path.name,
                    "chunk": chunk_number,
                })

        self.collection.add(
            ids=ids,
            documents=self.chunks,
            metadatas=metadatas,
        )

        print("Loaded policy files:", len(documents))
        print("Indexed policy chunks:", len(self.chunks))

    def retrieve(self, query, k=3, top_k=None):
        """Return the top matching policy chunks and cosine similarities."""
        if not self.chunks:
            raise RuntimeError(
                "Load policy documents before retrieval."
            )

        if not isinstance(query, str) or not query.strip():
            return []

        if top_k is not None:
            k = top_k

        if k < 1:
            return []

        result = self.collection.query(
            query_texts=[query],
            n_results=min(k, len(self.chunks)),
            include=["documents", "metadatas", "distances"],
        )

        retrieved = []

        for document, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            retrieved.append({
                "text": document,
                "source": metadata["source"],
                "chunk": metadata["chunk"],
                "score": 1.0 - float(distance),
                "similarity": 1.0 - float(distance),
            })

        return retrieved

    def answer_question(self, question):
        """Answer a question using the three most relevant policy chunks."""
        if not isinstance(question, str) or not question.strip():
            return {
                "question": question,
                "answer": UNSUPPORTED_ANSWER,
                "sources": [],
                "supported": False,
                "retrieved": [],
            }

        if not self.chunks:
            raise RuntimeError(
                "Load documents before answering questions."
            )

        results = self.retrieve(question, k=3)

        if not results:
            return {
                "question": question,
                "answer": UNSUPPORTED_ANSWER,
                "sources": [],
                "supported": False,
                "retrieved": [],
            }
        # Reject questions whose best policy match is below the threshold.
        best_similarity = results[0]["similarity"]

        if best_similarity < 0.32:
            return {
                "question": question,
                "answer": UNSUPPORTED_ANSWER,
                "sources": [],
                "supported": False,
                "retrieved": results,
            }

        context = "\n\n".join(
            f"[{item['source']}]\n{item['text']}"
            for item in results
        )

        system_prompt = (
            "POLICY ASSISTANT. Answer using ONLY the information "
            "in the context below. Do not use outside knowledge. "
            "If the context does not contain enough information, "
            f"reply exactly: {UNSUPPORTED_ANSWER}"
        )

        user_prompt = (
            f"CONTEXT:\n{context}\n"
            f"QUESTION:\n{question}"
        )

        # The official threshold will be calibrated from the 16-question
        # evaluation rather than guessed here.
        answer = call_llm(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=300,
        )

        supported = (
            answer.strip() != UNSUPPORTED_ANSWER
        )

        return {
            "question": question,
            "answer": answer.strip(),
            "sources": (
                list(dict.fromkeys(
                    item["source"] for item in results
                ))
                if supported else []
            ),
            "supported": supported,
            "retrieved": results,
        }


def main():
    """Run a small manual policy retrieval demonstration."""
    rag = PolicyRAG()
    rag.load_documents()

    questions = [
        "How long does a failed recharge refund take?",
        "Which discount is available to a long-term high-risk subscriber?",
        "Who won the cricket world cup final?",
    ]

    for question in questions:
        result = rag.answer_question(question)

        print("\n" + "=" * 65)
        print("Question:", question)
        print("Answer:", result["answer"])
        print("Supported:", result["supported"])
        print("Sources:", result["sources"])

        for item in result["retrieved"]:
            print(
                f"Similarity: {item['similarity']:.3f} | "
                f"{item['source']}"
            )


if __name__ == "__main__":
    main()
