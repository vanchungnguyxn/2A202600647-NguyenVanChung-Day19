"""Flat RAG using ChromaDB vector search."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
from openai import OpenAI

from src.corpus import documents_to_chunks, load_dataset

ANSWER_PROMPT = """Bạn là trợ lý trả lời câu hỏi dựa trên ngữ cảnh được cung cấp.
Chỉ dùng thông tin trong ngữ cảnh. Nếu không đủ thông tin, nói "Không đủ thông tin".

Ngữ cảnh:
{context}

Câu hỏi: {question}
"""


@dataclass
class FlatRAGStats:
    total_tokens: int = 0
    api_calls: int = 0
    elapsed_seconds: float = 0.0


@dataclass
class FlatRAG:
    client: OpenAI
    model: str = "gpt-4o-mini"
    top_k: int = 3
    stats: FlatRAGStats = field(default_factory=FlatRAGStats)
    _chroma: chromadb.ClientAPI | None = None
    _collection = None

    def index_corpus(self, corpus_path: Path) -> None:
        text = corpus_path.read_text(encoding="utf-8")
        chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
        self._index_chunks(chunks)

    def index_dataset(self, dataset_dir: Path) -> None:
        docs = load_dataset(dataset_dir)
        chunks = documents_to_chunks(docs)
        self._index_chunks(chunks)

    def _index_chunks(self, chunks: list[str]) -> None:
        self._chroma = chromadb.Client()
        self._collection = self._chroma.get_or_create_collection(
            name=f"ev_corpus_{uuid.uuid4().hex[:8]}"
        )
        self._collection.add(
            documents=chunks,
            ids=[f"chunk_{i}" for i in range(len(chunks))],
        )

    def retrieve(self, question: str) -> str:
        if self._collection is None:
            raise RuntimeError("Corpus chưa được index. Gọi index_corpus() trước.")
        results = self._collection.query(query_texts=[question], n_results=self.top_k)
        docs = results["documents"][0] if results["documents"] else []
        return "\n\n".join(docs)

    def answer(self, question: str) -> dict:
        context = self.retrieve(question)
        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": ANSWER_PROMPT.format(context=context, question=question),
                }
            ],
            temperature=0,
        )
        self.stats.elapsed_seconds += time.perf_counter() - start
        self.stats.api_calls += 1
        if response.usage:
            self.stats.total_tokens += response.usage.total_tokens

        return {
            "question": question,
            "context": context,
            "answer": response.choices[0].message.content or "",
        }
