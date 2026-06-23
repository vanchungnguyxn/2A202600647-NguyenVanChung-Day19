"""Bước 3: Thực thi truy vấn GraphRAG theo đúng 4 bước trong lab."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from openai import OpenAI

from src.graph_builder import KnowledgeGraph

ENTITY_PROMPT = """Trích xuất thực thể chính (công ty, chính sách, quốc gia, tổ chức) từ câu hỏi.
Chỉ trả về tên thực thể, không giải thích.

Câu hỏi: {question}
"""

ANSWER_PROMPT = """Answer the question using ONLY the knowledge graph facts below.
Quote specific numbers and metrics when present. Say "Insufficient information" only if no fact is relevant.

Context:
{context}

Question: {question}
"""


@dataclass
class QueryStats:
    total_tokens: int = 0
    api_calls: int = 0
    elapsed_seconds: float = 0.0


@dataclass
class GraphRAGQuery:
    client: OpenAI
    graph: KnowledgeGraph
    model: str = "gpt-4o-mini"
    hops: int = 2
    stats: QueryStats = field(default_factory=QueryStats)

    def receive_question(self, question: str) -> str:
        return question.strip()

    def extract_entity(self, question: str) -> str:
        # Ưu tiên entity có trong đồ thị
        from_graph = self.graph.find_entities_in_text(question, limit=1)
        if from_graph:
            return from_graph[0]

        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": ENTITY_PROMPT.format(question=question)}],
            temperature=0,
        )
        self.stats.elapsed_seconds += time.perf_counter() - start
        self.stats.api_calls += 1
        if response.usage:
            self.stats.total_tokens += response.usage.total_tokens
        entity = (response.choices[0].message.content or "").strip().strip("'\"")
        resolved = self.graph.resolve_entity(entity)
        return resolved or entity

    def traverse_graph(self, entity: str, question: str = "") -> list[tuple[str, str, str]]:
        """Bước 3.3: BFS 2-hop + keyword search trên đồ thị."""
        entities = [entity]
        entities.extend(self.graph.find_entities_in_text(question, limit=4))
        entities = list(dict.fromkeys(e for e in entities if e))

        bfs_edges = self.graph.get_neighbors_for_entities(entities, hops=self.hops)
        keyword_edges = self.graph.search_edges_by_question(question, limit=50)
        merged = list(dict.fromkeys(bfs_edges + keyword_edges))
        return self._rank_edges(question, merged, limit=35)

    def _rank_edges(self, question: str, edges: list[tuple[str, str, str]], limit: int) -> list[tuple[str, str, str]]:
        import re

        words = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
        scored: list[tuple[int, tuple[str, str, str]]] = []
        for edge in edges:
            blob = " ".join(edge).lower()
            score = sum(1 for w in words if w in blob)
            scored.append((score, edge))
        scored.sort(key=lambda x: (-x[0], x[1][0]))
        return [e for _, e in scored[:limit]]

    def textualize(self, edges: list[tuple[str, str, str]]) -> str:
        return self.graph.textualize_subgraph(edges)

    def generate_answer(self, question: str, context: str) -> str:
        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": ANSWER_PROMPT.format(context=context, question=question)}],
            temperature=0,
        )
        self.stats.elapsed_seconds += time.perf_counter() - start
        self.stats.api_calls += 1
        if response.usage:
            self.stats.total_tokens += response.usage.total_tokens
        return response.choices[0].message.content or ""

    def answer(self, question: str) -> dict:
        q = self.receive_question(question)
        entity = self.extract_entity(q)
        edges = self.traverse_graph(entity, question=q)
        context = self.textualize(edges)
        answer = self.generate_answer(q, context)
        return {
            "question": q,
            "entity": entity,
            "edges": edges,
            "context": context,
            "answer": answer,
            "num_edges": len(edges),
        }
