# Enterprise RAG & Automated LLM Evaluation Kit

A lightweight, production-ready Python toolkit for **Retrieval-Augmented Generation (RAG)** and **automated LLM evaluation**—featuring sentence-aware document chunking, hybrid lexical + semantic retrieval with zero heavy model downloads, a multi-provider LLM adapter (**AWS Bedrock**, **OpenAI-compatible**, and **Local Offline**), and automated scoring for **Faithfulness**, **Relevance**, and **Citation Groundedness**.

---

## Architecture

```mermaid
flowchart LR
    Docs["Documents (.md, .txt, .json, .jsonl)"] --> Ingest["Ingestion & Sentence-Aware Chunker"]
    Ingest --> Index["Hybrid Retriever (TF-IDF + LSA/SVD + RRF)"]
    Query["User Query / EvalCase"] --> Index
    Index -->|"Top-K Chunks"| Prompt["Grounded Prompt Builder"]
    Prompt --> Adapter{"Multi-Provider LLM Adapter"}
    Adapter -->|"local"| Local["Local Offline Extractive"]
    Adapter -->|"openai"| OpenAI["OpenAI-Compatible API"]
    Adapter -->|"bedrock"| Bedrock["AWS Bedrock Converse"]
    Local --> Resp["RAGResponse with [chunk_id] Citations"]
    OpenAI --> Resp
    Bedrock --> Resp
    Resp --> Eval["Automated RAGEvaluator"]
    Eval --> Metrics["Faithfulness | Relevance | Citation Groundedness"]
    Metrics --> Interfaces["Typer CLI & FastAPI Service"]
```

---

## Key Features

- **Document Ingestion & Chunking**: Loads `.txt`, `.md`, `.json`, and `.jsonl` files or directories and splits them into sentence-aware, overlapping chunks with character offsets and metadata (`src/rag_eval/ingestion.py`).
- **Lightweight Hybrid Retrieval**: Combines sparse **TF-IDF** lexical matching with dense **LSA (`TruncatedSVD`)** semantic projections and **Reciprocal Rank Fusion (RRF)** using `scikit-learn` and `numpy`—requiring zero external embedding downloads in CI or air-gapped environments, with safe JSON index persistence (`src/rag_eval/retrieval.py`).
- **Multi-Provider LLM Adapter** (`src/rag_eval/providers.py`):
  - `local`: Deterministic extractive-grounded generator with inline `[chunk_id]` citations for offline development and CI.
  - `openai`: HTTPX client for OpenAI and OpenAI-compatible endpoints (vLLM, Ollama, LiteLLM).
  - `bedrock`: AWS Bedrock Runtime adapter using the unified `converse()` API.
- **Automated RAG Evaluation** (`src/rag_eval/evaluator.py`):
  - **Faithfulness**: Claim-level support verification against retrieved chunks.
  - **Answer Relevance**: Query-to-answer semantic and stem coverage (plus optional reference-answer comparison).
  - **Context Relevance**: Retrieval quality and expected document recall.
  - **Citation Groundedness**: Validates that every inline `[chunk_id]` exists in the retrieved context and supports the specific claim it is attached to, catching fabricated citations.
- **CLI & FastAPI Service**: Ready-to-use `rag-eval` CLI (`ingest`, `query`, `eval`, `serve`) and FastAPI REST API (`/health`, `/stats`, `/ingest`, `/query`, `/evaluate`) with Docker support.

---

## Quickstart

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. CLI Usage (100% Offline Mode)

```bash
# Ingest sample enterprise documents into a local JSON index
rag-eval ingest data/sample_docs --index .rag_index/index.json

# Query with automated faithfulness & citation evaluation
rag-eval query "What encryption standard is required for data at rest?" \
  --index .rag_index/index.json \
  --provider local

# Run batch evaluation over a dataset and export a JSON report
rag-eval eval data/sample_eval_dataset.json \
  --index .rag_index/index.json \
  --out eval_reports/report.json
```

### 3. FastAPI Server

```bash
rag-eval serve --host 0.0.0.0 --port 8000 --index .rag_index/index.json
```

Example API calls:

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How long must audit logs be retained?", "top_k": 4, "evaluate": true}'
```

### 4. Docker

```bash
docker build -t enterprise-rag-eval-kit .
docker run -p 8000:8000 -e RAG_PROVIDER=local enterprise-rag-eval-kit
```

---

## Multi-Provider Configuration

Configure via environment variables (see `.env.example`) or `ProviderConfig`:

| Provider | Env / Config | Example Model |
| :--- | :--- | :--- |
| `local` | `RAG_PROVIDER=local` | `local-extractive-v1` |
| `openai` | `RAG_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_BASE_URL` | `gpt-4o-mini` |
| `bedrock` | `RAG_PROVIDER=bedrock`, `AWS_REGION` | `anthropic.claude-3-5-sonnet-20241022-v2:0` |

---

## Project Structure

```text
enterprise-rag-eval-kit/
├── src/rag_eval/
│   ├── __init__.py
│   ├── models.py          # Pydantic schemas for documents, chunks, responses, and eval reports
│   ├── ingestion.py       # Multi-format loader and sentence-aware overlapping chunker
│   ├── retrieval.py       # Hybrid TF-IDF + LSA/SVD + RRF retriever with JSON persistence
│   ├── providers.py       # Local Offline, OpenAI-compatible, and AWS Bedrock adapters
│   ├── pipeline.py        # End-to-end RAG orchestration and citation extraction
│   ├── evaluator.py       # Faithfulness, relevance, and citation groundedness evaluator
│   ├── api.py             # FastAPI service
│   └── cli.py             # Typer CLI
├── data/
│   ├── sample_docs/       # Sample enterprise security & SLA documents
│   └── sample_eval_dataset.json
├── tests/                 # Pytest unit and integration test suite
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Running Tests

```bash
pytest
```

---

## License

MIT License — see [LICENSE](LICENSE).
