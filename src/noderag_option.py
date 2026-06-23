"""Option C: NodeRAG - chuẩn bị workspace và hướng dẫn chạy all-in-one."""

from __future__ import annotations

import shutil
from pathlib import Path

from src.corpus import load_dataset


def prepare_noderag_workspace(dataset_dir: Path, workspace_dir: Path) -> Path:
    """Copy corpus vào thư mục input của NodeRAG."""
    input_dir = workspace_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    for old in input_dir.glob("*.txt"):
        old.unlink()

    docs = load_dataset(dataset_dir)
    for doc in docs:
        out = input_dir / f"{doc.doc_id}.txt"
        out.write_text(f"# {doc.title}\n\n{doc.text}", encoding="utf-8")

    print(f"NodeRAG workspace: {workspace_dir}")
    print(f"  → {len(docs)} files trong {input_dir}")
    print("  Chạy tiếp: python -m NodeRAG.build -f", workspace_dir)
    return workspace_dir


def try_noderag_query(workspace_dir: Path, question: str) -> str | None:
    """Thử truy vấn NodeRAG nếu đã build index."""
    try:
        from NodeRAG import NodeConfig, NodeSearch
    except ImportError:
        print("NodeRAG chưa cài. Chạy: pip install NodeRAG")
        return None

    config_path = workspace_dir / "Node_config.yaml"
    if not config_path.exists():
        print("Chưa có Node_config.yaml. Chạy build trước:")
        print(f"  python -m NodeRAG.build -f {workspace_dir}")
        return None

    config = NodeConfig.from_main_folder(str(workspace_dir))
    search = NodeSearch(config)
    result = search.answer(question)
    return result.response
