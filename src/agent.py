from typing import Callable

from .store import EmbeddingStore


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str]) -> None:
        self.store = store
        self.llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3) -> str:
        k = max(0, int(top_k))
        results = self.store.search(question, top_k=k) if k else []

        context_blocks: list[str] = []
        for index, result in enumerate(results, start=1):
            content = (result.get("content") or "").strip()
            metadata = result.get("metadata") or {}
            score = result.get("score")

            header_parts = [f"[{index}]"]
            if isinstance(score, (int, float)):
                header_parts.append(f"score={score:.3f}")
            elif score is not None:
                header_parts.append(f"score={score}")

            if isinstance(metadata, dict):
                source = metadata.get("source") or metadata.get("doc_id") or metadata.get("id")
                if source:
                    header_parts.append(f"source={source}")

            context_blocks.append(" ".join(header_parts))
            if content:
                context_blocks.append(content)
            context_blocks.append("")

        context_text = "\n".join(context_blocks).strip()
        if not context_text:
            context_text = "(no relevant context retrieved)"

        prompt = (
            "## ROLE\n"
            "You are a precise and trustworthy question-answering assistant. "
            "Your sole source of truth is the provided CONTEXT.\n\n"

            "## TASK\n"
            "Answer the user's QUESTION based strictly on the given CONTEXT. "
            "Do not use any external knowledge or assumptions.\n\n"

            "## RULES\n"
            "- ONLY use information explicitly stated in the CONTEXT.\n"
            "- If the CONTEXT does not contain enough information to answer, respond exactly with: "
            "\"I don't have enough information in the provided context to answer this question.\"\n"
            "- Do NOT fabricate, guess, or infer beyond what is written in the CONTEXT.\n"
            "- Keep your answer concise, accurate, and directly relevant to the QUESTION.\n"
            "- If the CONTEXT contains partial information, share what is available and clearly state the limitation.\n\n"

            "## STEP-BY-STEP INSTRUCTIONS\n"
            "1. Read the CONTEXT carefully and completely.\n"
            "2. Identify the parts of the CONTEXT that are relevant to the QUESTION.\n"
            "3. Formulate an answer using only those relevant parts.\n"
            "4. If no relevant information is found, apply the fallback rule above.\n"
            "5. Return a clear, well-structured answer.\n\n"

            "## CONTEXT\n"
            f"{context_text}\n\n"

            "## QUESTION\n"
            f"{question}\n\n"

            "## ANSWER\n"
        )
        return self.llm_fn(prompt)
