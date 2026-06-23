"""Entity & relation extraction using LLM."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI

from src.corpus import load_dataset
from src.langchain_llm import invoke_llm

EXTRACTION_PROMPT = """Bạn trích xuất triplet (subject, predicate, object) từ văn bản ngành xe điện.
Quy tắc BẮT BUỘC:
- subject/object: tên riêng ngắn gọn (Tesla, CATL, US, Inflation Reduction Act, 2020) — KHÔNG dùng cả câu làm entity.
- predicate HOA tiếng Anh, chỉ dùng: FOUNDED_BY, CEO_OF, FOUNDED_IN, ACQUIRED_BY, INVESTED_IN, LOCATED_IN,
  PRODUCES, OWNS, MARKET_SHARE, FORECASTS, REGULATES, PARTNERS_WITH, PASSED_IN, DISPLACES, DOMINATES, HAS_METRIC, REPORTS.
- HAS_METRIC dùng cho số liệu (thị phần %, doanh số, đầu tư $).
- Chỉ trích facts có trong văn bản. Trả về JSON array.

Ví dụ:
Input: "Tesla sales in the U.S. were down 13.3% year over year in Q1 2024."
Output:
[
  {{"subject": "Tesla", "predicate": "HAS_METRIC", "object": "US sales down 13.3% YoY Q1 2024"}}
]

Văn bản:
{text}
"""

ALLOWED_PREDICATES = {
    "FOUNDED_BY", "CEO_OF", "FOUNDED_IN", "ACQUIRED_BY", "INVESTED_IN", "LOCATED_IN",
    "PRODUCES", "OWNS", "MARKET_SHARE", "FORECASTS", "REGULATES", "PARTNERS_WITH",
    "PASSED_IN", "DISPLACES", "DOMINATES", "HAS_METRIC", "REPORTS", "ACQUIRED",
    "INVESTED_IN", "SUBSIDY_AMOUNT",
}


@dataclass
class ExtractionStats:
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_seconds: float = 0.0
    api_calls: int = 0


@dataclass
class TripleExtractor:
    client: OpenAI
    model: str = "gpt-4o-mini"
    stats: ExtractionStats = field(default_factory=ExtractionStats)

    def extract_from_text(self, text: str, use_langchain: bool = True) -> list[dict[str, str]]:
        prompt = EXTRACTION_PROMPT.format(text=text)
        start = time.perf_counter()

        if use_langchain:
            content, tokens = invoke_llm(prompt, model=self.model)
            self.stats.api_calls += 1
            self.stats.elapsed_seconds += time.perf_counter() - start
            self.stats.total_tokens += tokens
        else:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            elapsed = time.perf_counter() - start
            usage = response.usage
            self.stats.api_calls += 1
            self.stats.elapsed_seconds += elapsed
            if usage:
                self.stats.total_tokens += usage.total_tokens
                self.stats.prompt_tokens += usage.prompt_tokens
                self.stats.completion_tokens += usage.completion_tokens
            content = response.choices[0].message.content or "[]"

        return self._filter_triples(self._parse_triples(content))

    @staticmethod
    def _filter_triples(triples: list[dict[str, str]]) -> list[dict[str, str]]:
        clean: list[dict[str, str]] = []
        for t in triples:
            subj, obj = t["subject"], t["object"]
            pred = t["predicate"]
            if len(subj) > 80 or len(obj) > 120:
                continue
            if len(subj.split()) > 10 or len(obj.split()) > 15:
                continue
            if subj.lower() == obj.lower():
                continue
            clean.append(t)
        return clean

    def extract_from_corpus(self, corpus_path: Path) -> list[dict[str, str]]:
        text = corpus_path.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        all_triples: list[dict[str, str]] = []
        for para in paragraphs:
            triples = self.extract_from_text(para)
            all_triples.extend(triples)
        return all_triples

    def extract_from_dataset(self, dataset_dir: Path, max_docs: int | None = None) -> list[dict[str, str]]:
        docs = load_dataset(dataset_dir)
        if max_docs:
            docs = docs[:max_docs]
        all_triples: list[dict[str, str]] = []
        for i, doc in enumerate(docs, 1):
            print(f"  [{i}/{len(docs)}] {doc.doc_id}: {doc.title[:60]}...")
            triples = self.extract_from_text(doc.text)
            all_triples.extend(triples)
        return all_triples

    @staticmethod
    def _parse_triples(content: str) -> list[dict[str, str]]:
        match = re.search(r"\[.*\]", content, re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group())
        except json.JSONDecodeError:
            return []
        valid = []
        for item in data:
            if isinstance(item, dict) and {"subject", "predicate", "object"} <= item.keys():
                valid.append(
                    {
                        "subject": str(item["subject"]).strip(),
                        "predicate": str(item["predicate"]).strip().upper(),
                        "object": str(item["object"]).strip(),
                    }
                )
        return valid

    def save_triples(self, triples: list[dict[str, str]], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        deduped = self.deduplicate_triples(triples)
        path.write_text(json.dumps(deduped, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def deduplicate_triples(triples: list[dict[str, str]]) -> list[dict[str, str]]:
        seen: set[tuple[str, str, str]] = set()
        unique: list[dict[str, str]] = []
        for t in triples:
            key = (t["subject"], t["predicate"], t["object"])
            if key not in seen:
                seen.add(key)
                unique.append(t)
        return unique

    @staticmethod
    def load_triples(path: Path) -> list[dict[str, str]]:
        return json.loads(path.read_text(encoding="utf-8"))
