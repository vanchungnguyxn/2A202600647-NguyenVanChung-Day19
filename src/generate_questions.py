"""Sinh câu hỏi benchmark từ nội dung thực tế trong dataset/ (không tự bịa corpus)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.corpus import load_dataset
from src.langchain_llm import invoke_llm

GENERATE_20_PROMPT = """Dựa CHỈ trên văn bản corpus bên dưới về ngành xe điện Mỹ, hãy tạo đúng 20 câu hỏi benchmark.
Mỗi câu phải có ground_truth trích dẫn trực tiếp từ corpus (không bịa).
Trả về JSON array:
[{{"id": 1, "question": "...", "ground_truth": "..."}}]

Corpus:
{text}
"""

GENERATE_5_PROMPT = """Dựa CHỈ trên văn bản corpus bên dưới, tạo đúng 5 câu hỏi PHỨC TẠP (multi-hop, cần nối nhiều thực thể/quan hệ).
Trả về JSON array:
[{{"id": 1, "question": "...", "ground_truth": "..."}}]

Corpus:
{text}
"""


def _build_corpus_sample(dataset_dir: Path, max_chars: int = 25000) -> str:
    docs = load_dataset(dataset_dir)
    parts = []
    total = 0
    for doc in docs:
        block = f"### {doc.doc_id}: {doc.title}\n{doc.text}\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n".join(parts)


def _parse_questions(content: str) -> list[dict]:
    match = re.search(r"\[.*\]", content, re.DOTALL)
    if not match:
        return []
    data = json.loads(match.group())
    return [
        {"id": i + 1, "question": q["question"], "ground_truth": q["ground_truth"]}
        for i, q in enumerate(data)
        if isinstance(q, dict) and "question" in q and "ground_truth" in q
    ]


def generate_questions(dataset_dir: Path, output_dir: Path, model: str | None = None) -> tuple[Path, Path]:
    corpus = _build_corpus_sample(dataset_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    path_20 = output_dir / "benchmark_20questions.json"
    path_5 = output_dir / "evaluation_5questions.json"

    print("Sinh 20 câu benchmark từ dataset...")
    raw_20, _ = invoke_llm(GENERATE_20_PROMPT.format(text=corpus), model=model)
    q20 = _parse_questions(raw_20)
    path_20.write_text(json.dumps(q20, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Sinh 5 câu phức tạp từ dataset...")
    raw_5, _ = invoke_llm(GENERATE_5_PROMPT.format(text=corpus), model=model)
    q5 = _parse_questions(raw_5)
    path_5.write_text(json.dumps(q5, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"→ {len(q20)} câu benchmark, {len(q5)} câu evaluation")
    return path_5, path_20


def ensure_questions(dataset_dir: Path, output_dir: Path, regenerate: bool = False) -> tuple[Path, Path]:
    path_20 = output_dir / "benchmark_20questions.json"
    path_5 = output_dir / "evaluation_5questions.json"
    if regenerate or not path_20.exists() or not path_5.exists():
        return generate_questions(dataset_dir, output_dir)
    return path_5, path_20
