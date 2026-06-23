# Lab Day 19: GraphRAG — US EV Sector Corpus

**Corpus duy nhất:** `dataset/doc_*.txt` (70 documents, không tự tạo data mới)

---

## Cài đặt (1 lần)

```powershell
cd E:\VinAI20K\Day19-Track3
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Sửa .env: điền OPENAI_API_KEY

### Chạy benchmark lại (không cần extract lại, ~5–10 phút)

```powershell
python main.py --benchmark
```

### Option C — NodeRAG (tùy chọn, cần Python 3.11)

NodeRAG **không cài được** trên Python 3.14. Dùng Option A (NetworkX) là đủ cho lab.

```powershell
py -3.11 -m venv .venv-noderag
.venv-noderag\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-noderag.txt
python main.py --extract --backend noderag
```

---

## Lệnh chạy lab

### Chạy đủ 4 bước + deliverables (khuyên dùng)

```powershell
python main.py --all
```

Tương đương:

```powershell
python main.py --extract --generate-questions --benchmark
```

### Chạy từng bước

| Bước | Lệnh | Output |
|------|------|--------|
| **1 Indexing** | `python main.py --extract` | `outputs/triples_cache.json` |
| **2 Construction** | (tự chạy sau bước 1) | `outputs/knowledge_graph.png` |
| **3 Query demo** | `python main.py --demo` | console (4 sub-steps) |
| **4 Evaluation** | `python main.py --benchmark` | `outputs/evaluation_5results.csv`, `outputs/benchmark_results.csv` |

### Option B — Neo4j

```powershell
python main.py --extract --backend neo4j
```

### Option C — NodeRAG workspace

```powershell
python main.py --extract --backend noderag
```

---

## Phần 1: Research (trả lời báo cáo)

### 1. Entity vs Attribute?
- **Entity (Node):** đối tượng có quan hệ — Tesla, CATL, Inflation Reduction Act, US
- **Attribute:** giá trị mô tả nội bộ; trong GraphRAG được nâng thành edge (`HAS_METRIC → 2.4%`) để traverse được

### 2. Tại sao deduplication quan trọng?
- Gộp alias (IRA / Inflation Reduction Act) tránh node trùng → BFS retrieval chính xác, đồ thị gọn

### 3. BFS vs Vector Search?
- **BFS:** đi theo quan hệ multi-hop (Tesla → sales metric → market)
- **Vector (ChromaDB):** tìm chunk tương tự, nhanh nhưng dễ thiếu thông tin phân tán → hallucination

---

## Deliverables (outputs/)

| # | Yêu cầu | File |
|---|---------|------|
| 1 | Source code | `main.py`, `graphrag_lab.ipynb`, `src/` |
| 2 | Ảnh đồ thị | `outputs/knowledge_graph.png` |
| 3 | Bảng 20 câu benchmark | `outputs/benchmark_results.csv` |
| 4 | Cost analysis | `outputs/cost_analysis.json` |
| + | 5 câu phức tạp | `outputs/evaluation_5results.csv` |
| + | Hallucination report | `outputs/hallucination_report.md` |

---

## Pipeline (đúng lab)

```
dataset/doc_*.txt
    ↓ Bước 1: LLM extract triples (subject, predicate, object)
outputs/triples_cache.json
    ↓ Bước 2: NetworkX graph + matplotlib
outputs/knowledge_graph.png
    ↓ Bước 3: Câu hỏi → Entity → BFS 2-hop → Textualize → LLM
    ↓ Bước 4: Flat RAG (ChromaDB) vs GraphRAG — 5 + 20 câu
outputs/benchmark_results.csv
```
