"""Benchmark Flat RAG vs GraphRAG on 20 questions."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from openai import OpenAI

from src.flat_rag import FlatRAG
from src.graph_query import GraphRAGQuery

JUDGE_PROMPT = """Đánh giá câu trả lời của hệ thống so với ground truth.
Trả về JSON: {{"correct": true/false, "reason": "..."}}

Ground truth: {ground_truth}
Câu trả lời hệ thống: {answer}
"""


def judge_answer(client: OpenAI, model: str, ground_truth: str, answer: str) -> dict:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(ground_truth=ground_truth, answer=answer),
            }
        ],
        temperature=0,
    )
    content = response.choices[0].message.content or "{}"
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {"correct": False, "reason": "Không parse được kết quả judge"}


def run_benchmark(
    questions_path: Path,
    flat_rag: FlatRAG,
    graph_rag: GraphRAGQuery,
    client: OpenAI,
    model: str = "gpt-4o-mini",
    output_path: Path | None = None,
) -> pd.DataFrame:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    rows = []

    for q in questions:
        flat_result = flat_rag.answer(q["question"])
        graph_result = graph_rag.answer(q["question"])

        flat_judge = judge_answer(client, model, q["ground_truth"], flat_result["answer"])
        graph_judge = judge_answer(client, model, q["ground_truth"], graph_result["answer"])

        flat_correct = bool(flat_judge.get("correct", False))
        graph_correct = bool(graph_judge.get("correct", False))
        hallucination = not flat_correct and graph_correct

        rows.append(
            {
                "id": q["id"],
                "question": q["question"],
                "ground_truth": q["ground_truth"],
                "flat_rag_answer": flat_result["answer"],
                "flat_rag_correct": flat_correct,
                "graph_rag_answer": graph_result["answer"],
                "graph_rag_correct": graph_correct,
                "graph_rag_hallucination_case": hallucination,
                "flat_judge_reason": flat_judge.get("reason", ""),
                "graph_judge_reason": graph_judge.get("reason", ""),
            }
        )

    df = pd.DataFrame(rows)
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


def summarize_results(df: pd.DataFrame) -> dict:
    flat_acc = float(df["flat_rag_correct"].mean() * 100)
    graph_acc = float(df["graph_rag_correct"].mean() * 100)
    hallucinations = int(df["graph_rag_hallucination_case"].sum())
    return {
        "num_questions": len(df),
        "flat_rag_accuracy_pct": round(flat_acc, 1),
        "graph_rag_accuracy_pct": round(graph_acc, 1),
        "hallucination_cases": hallucinations,
    }
