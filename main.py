"""
Lab Day 19: GraphRAG — corpus từ dataset/doc_*.txt

Lệnh chạy đầy đủ (xem README.md):
  python main.py --all
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from src.benchmark import run_benchmark, summarize_results
from src.extraction import TripleExtractor
from src.flat_rag import FlatRAG
from src.generate_questions import ensure_questions
from src.graph_builder import KnowledgeGraph
from src.graph_query import GraphRAGQuery
from src.noderag_option import prepare_noderag_workspace

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).parent
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"


def get_client() -> tuple[OpenAI, str]:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_openai_api_key_here":
        raise SystemExit("Thiếu OPENAI_API_KEY. Copy .env.example thành .env và điền API key.")
    return OpenAI(api_key=api_key), os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def _load_extraction_stats() -> dict:
    path = OUTPUT_DIR / "extraction_stats.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def step1_extract_triples(max_docs: int | None = None):
    client, model = get_client()
    extractor = TripleExtractor(client=client, model=model)
    docs_n = len(list(DATASET_DIR.glob("doc_*.txt")))
    if max_docs:
        docs_n = min(docs_n, max_docs)
    print(f"\n═══ BƯỚC 1: INDEXING (LLM → triples) ═══")
    print(f"Corpus: {docs_n} file trong dataset/")
    triples = extractor.extract_from_dataset(DATASET_DIR, max_docs=max_docs)
    triples = TripleExtractor.deduplicate_triples(triples)
    extractor.save_triples(triples, OUTPUT_DIR / "triples_cache.json")
    stats = {
        "total_tokens": extractor.stats.total_tokens,
        "elapsed_seconds": round(extractor.stats.elapsed_seconds, 2),
        "api_calls": extractor.stats.api_calls,
    }
    (OUTPUT_DIR / "extraction_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"→ {len(triples)} triples | {stats['total_tokens']} tokens | {stats['elapsed_seconds']}s")
    if triples:
        t = triples[0]
        print(f"  Ví dụ: ({t['subject']}, {t['predicate']}, {t['object']})")
    return triples, extractor.stats


def step2_build_graph(triples: list[dict], backend: str = "networkx") -> KnowledgeGraph:
    print(f"\n═══ BƯỚC 2: CONSTRUCTION — Option {backend.upper()} ═══")
    kg = KnowledgeGraph()
    kg.build_from_triples(triples)
    kg.save(OUTPUT_DIR / "knowledge_graph.json")
    kg.visualize(OUTPUT_DIR / "knowledge_graph.png")
    print(f"→ {kg.num_nodes} nodes, {kg.num_edges} edges")
    print(f"→ Ảnh: outputs/knowledge_graph.png (ego-graph)")
    print(f"→ Ảnh: outputs/knowledge_graph_full.png (full {kg.num_nodes} nodes)")
    if backend == "neo4j":
        from src.neo4j_export import export_to_neo4j
        export_to_neo4j(kg)
    elif backend == "noderag":
        prepare_noderag_workspace(DATASET_DIR, ROOT / "noderag_workspace")
    return kg


def step3_query_demo(kg: KnowledgeGraph) -> None:
    print(f"\n═══ BƯỚC 3: QUERY (4 bước) ═══")
    client, model = get_client()
    gr = GraphRAGQuery(client=client, graph=kg, model=model, hops=2)
    q = "What was the electric share of new vehicle sales in the U.S. in 2020?"
    print(f"3.1 Nhận câu hỏi: {q}")
    entity = gr.extract_entity(q)
    print(f"3.2 Entity: {entity}")
    edges = gr.traverse_graph(entity, question=q)
    print(f"3.3 BFS 2-hop: {len(edges)} cạnh")
    ctx = gr.textualize(edges)
    print(f"3.4 Textualization:\n{ctx}")
    print(f"→ Trả lời: {gr.generate_answer(q, ctx)}")


def step4_benchmark(kg: KnowledgeGraph) -> None:
    print(f"\n═══ BƯỚC 4: EVALUATION (Flat RAG vs GraphRAG) ═══")
    client, model = get_client()
    path_5, path_20 = ensure_questions(DATASET_DIR, OUTPUT_DIR, regenerate=False)

    flat = FlatRAG(client=client, model=model)
    print("Flat RAG: ChromaDB index từ dataset/ ...")
    flat.index_dataset(DATASET_DIR)
    gr = GraphRAGQuery(client=client, graph=kg, model=model, hops=2)

    print("\n[4a] 5 câu hỏi phức tạp (multi-hop)")
    df5 = run_benchmark(path_5, flat, gr, client, model, OUTPUT_DIR / "evaluation_5results.csv")
    s5 = summarize_results(df5)
    print(f"  Flat {s5['flat_rag_accuracy_pct']}% | Graph {s5['graph_rag_accuracy_pct']}% | Hallucination {s5['hallucination_cases']}")

    print("\n[4b] 20 câu benchmark (deliverable)")
    df20 = run_benchmark(path_20, flat, gr, client, model, OUTPUT_DIR / "benchmark_20results.csv")
    s20 = summarize_results(df20)
    print(f"  Flat {s20['flat_rag_accuracy_pct']}% | Graph {s20['graph_rag_accuracy_pct']}% | Hallucination {s20['hallucination_cases']}")

    shutil.copy(OUTPUT_DIR / "benchmark_20results.csv", OUTPUT_DIR / "benchmark_results.csv")

    hall = pd.concat([
        df5[df5["graph_rag_hallucination_case"]],
        df20[df20["graph_rag_hallucination_case"]],
    ]).drop_duplicates(subset=["question"])
    report = OUTPUT_DIR / "hallucination_report.md"
    if len(hall):
        lines = ["# Hallucination: Flat RAG sai, GraphRAG đúng\n"]
        for _, row in hall.iterrows():
            lines += [f"## {row['question']}\n", f"- Flat: {row['flat_rag_answer']}\n", f"- Graph: {row['graph_rag_answer']}\n"]
        report.write_text("\n".join(lines), encoding="utf-8")
    else:
        report.write_text("# Không có case Flat sai / Graph đúng trong lần chạy này.\n", encoding="utf-8")

    cost_path = OUTPUT_DIR / "cost_analysis.json"
    cost = json.loads(cost_path.read_text(encoding="utf-8")) if cost_path.exists() else {}
    cost["benchmark_5"] = s5
    cost["benchmark_20"] = s20
    cost_path.write_text(json.dumps(cost, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ Deliverables: outputs/benchmark_results.csv, outputs/hallucination_report.md")


def _write_cost(triples: list, kg: KnowledgeGraph, extractor_stats=None) -> None:
    cost = {
        "dataset": str(DATASET_DIR),
        "num_documents": len(list(DATASET_DIR.glob("doc_*.txt"))),
        "graph": {"num_nodes": kg.num_nodes, "num_edges": kg.num_edges, "num_triples": len(triples)},
        "extraction": _load_extraction_stats() if extractor_stats is None else {
            "total_tokens": extractor_stats.total_tokens,
            "elapsed_seconds": round(extractor_stats.elapsed_seconds, 2),
            "api_calls": extractor_stats.api_calls,
        },
    }
    (OUTPUT_DIR / "cost_analysis.json").write_text(json.dumps(cost, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Lab Day 19 — GraphRAG")
    p.add_argument("--all", action="store_true", help="Chạy đủ: extract + questions + benchmark")
    p.add_argument("--extract", action="store_true", help="Bước 1")
    p.add_argument("--generate-questions", action="store_true", help="Sinh câu hỏi từ dataset/ → outputs/")
    p.add_argument("--benchmark", action="store_true", help="Bước 4")
    p.add_argument("--demo", action="store_true", help="Bước 3 demo")
    p.add_argument("--backend", choices=["networkx", "neo4j", "noderag"], default="networkx")
    p.add_argument("--max-docs", type=int, default=None)
    args = p.parse_args()

    if args.all:
        args.extract = args.generate_questions = args.benchmark = True

    if not any([args.extract, args.benchmark, args.demo, args.generate_questions]):
        p.print_help()
        return

    if not list(DATASET_DIR.glob("doc_*.txt")):
        raise SystemExit(f"Không có doc_*.txt trong {DATASET_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Corpus: dataset/ ({len(list(DATASET_DIR.glob('doc_*.txt')))} files)")

    extractor_stats = None
    if args.extract:
        triples, extractor_stats = step1_extract_triples(args.max_docs)
    else:
        cache = OUTPUT_DIR / "triples_cache.json"
        if not cache.exists():
            raise SystemExit("Chưa có triples. Chạy: python main.py --extract hoặc --all")
        triples = TripleExtractor.load_triples(cache)
        print(f"Triples cache: {len(triples)}")

    kg = step2_build_graph(triples, backend=args.backend)
    _write_cost(triples, kg, extractor_stats)

    if args.generate_questions:
        ensure_questions(DATASET_DIR, OUTPUT_DIR, regenerate=True)

    if args.demo:
        step3_query_demo(kg)
    elif not args.benchmark:
        step3_query_demo(kg)

    if args.benchmark:
        step4_benchmark(kg)

    print("\n✓ Hoàn tất. Xem outputs/ và README.md")


if __name__ == "__main__":
    main()
