"""Load and prepare documents from dataset/."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    doc_id: str
    title: str
    query: str
    text: str


def _parse_doc(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    query = ""
    title = ""
    content = raw

    if "Full Content:" in raw:
        header, content = raw.split("Full Content:", 1)
        for line in header.splitlines():
            if line.startswith("Query:"):
                query = line.removeprefix("Query:").strip()
            elif line.startswith("Title:"):
                title = line.removeprefix("Title:").strip()

    # Remove boilerplate / duplicate lines
    lines: list[str] = []
    seen: set[str] = set()
    for line in content.splitlines():
        line = line.strip()
        if not line or len(line) < 20:
            continue
        if line.lower().startswith(("download", "contact us", "cookie", "privacy", "©")):
            continue
        key = line[:80].lower()
        if key in seen:
            continue
        seen.add(key)
        lines.append(line)

    text = "\n".join(lines)
    return Document(
        doc_id=path.stem,
        title=title or path.stem,
        query=query,
        text=text,
    )


def load_dataset(dataset_dir: Path, max_chars: int = 6000) -> list[Document]:
    paths = sorted(
        dataset_dir.glob("doc_*.txt"),
        key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)) if re.search(r"(\d+)", p.stem) else 0,
    )
    docs = [_parse_doc(p) for p in paths]
    for doc in docs:
        if len(doc.text) > max_chars:
            doc.text = doc.text[:max_chars]
    return [d for d in docs if d.text.strip()]


def documents_to_chunks(docs: list[Document], chunk_size: int = 1200) -> list[str]:
    chunks: list[str] = []
    for doc in docs:
        header = f"[{doc.doc_id}] {doc.title}\n"
        body = doc.text
        if len(body) <= chunk_size:
            chunks.append(header + body)
            continue
        paragraphs = [p.strip() for p in body.split("\n") if p.strip()]
        current = header
        for para in paragraphs:
            if len(current) + len(para) + 1 > chunk_size and current.strip():
                chunks.append(current.strip())
                current = header
            current += para + "\n"
        if current.strip():
            chunks.append(current.strip())
    return chunks
