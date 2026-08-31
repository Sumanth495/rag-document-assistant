"""Generation layer: assembles retrieved chunks into a prompt, calls the LLM,
and forces the model to cite which chunk(s) it used for each claim.

This is deliberately the "use the framework" layer — LangChain's ChatOpenAI
wrapper (pointed at OpenRouter) and prompt templates handle plumbing (message formatting, streaming)
that doesn't need to be reinvented, so effort goes into the retrieval quality
above and the citation-forcing prompt below instead.
"""
from __future__ import annotations

from dataclasses import dataclass

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings

SYSTEM_PROMPT = """You are a document assistant. Answer the user's question using ONLY the
provided context chunks. Every factual claim must end with a citation marker like [1], [2]
referencing the chunk number it came from. If the context doesn't contain the answer, say so
plainly instead of guessing — do not use outside knowledge."""


@dataclass
class RAGAnswer:
    answer: str
    sources: list[dict]


class RAGChain:
    def __init__(self, model: str | None = None):
        # OpenRouter exposes an OpenAI-compatible endpoint, so ChatOpenAI works
        # unmodified — just point base_url at OpenRouter and use its API key.
        self.llm = ChatOpenAI(
            model=model or settings.llm_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            max_tokens=1024,
            temperature=0.1,
        )

    def answer(self, query: str, retrieved_chunks: list[dict]) -> RAGAnswer:
        context_block = self._format_context(retrieved_chunks)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Context:\n{context_block}\n\n"
                    f"Question: {query}\n\n"
                    "Answer with inline citation markers like [1], [2] after each claim."
                )
            ),
        ]
        response = self.llm.invoke(messages)
        return RAGAnswer(answer=response.content, sources=retrieved_chunks)

    def stream_answer(self, query: str, retrieved_chunks: list[dict]):
        context_block = self._format_context(retrieved_chunks)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Context:\n{context_block}\n\n"
                    f"Question: {query}\n\n"
                    "Answer with inline citation markers like [1], [2] after each claim."
                )
            ),
        ]
        for chunk in self.llm.stream(messages):
            yield chunk.content

    @staticmethod
    def _format_context(chunks: list[dict]) -> str:
        lines = []
        for i, c in enumerate(chunks, start=1):
            meta = c.get("metadata", {})
            source = meta.get("source", "unknown")
            page = meta.get("page_number", "?")
            lines.append(f"[{i}] (source: {source}, page: {page})\n{c['text']}")
        return "\n\n".join(lines)
