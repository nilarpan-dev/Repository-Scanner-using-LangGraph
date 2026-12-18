# Codebase Detective

Codebase Detective is a read-only, AI-powered software engineering assistant that inspects software repositories, answers developer questions using retrieved source code, and backs every claim with verified file and line references.

## Core Architecture & Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| LLM | Groq (`openai/gpt-oss-20b`) |
| LLM & Agent Framework | LangChain + LangGraph (`StateGraph`, `ToolNode`) |
| Validation | Pydantic v2 |
| Embeddings | Local `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Vector Store | ChromaDB (`PersistentClient`) |
| Persistence | SQLite via `langgraph-checkpoint-sqlite` (`SqliteSaver`) |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for architecture diagrams.

## Prerequisites & Installation

```bash
cd ~/Projects/codebase-detective
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment Configuration

Copy `.env.example` to `.env` and add your Groq API key:

```bash
cp .env.example .env
```

Key environment variables:
- `GROQ_API_KEY`: Required for live Groq LLM calls (`cli chat` and `RUN_LIVE_LLM_TESTS=1`).
- `CODEBASE_DETECTIVE_CHECKPOINT_DB`: Optional SQLite checkpoint path (default: `data/checkpoints.sqlite`).
- `CODEBASE_DETECTIVE_LOG_LEVEL`: Optional structured logging level (default: `WARNING`).

## CLI Usage

### 1. Health Check

```bash
PYTHONPATH=. .venv/bin/python -m app.codebase_detective.cli health --repo .
```

### 2. Index a Repository

Scans supported source files, skips sensitive/DB files (`.env`, `*.sqlite`, `*.db`, `.git`, `.venv`), performs incremental SHA-256 change detection, and stores embeddings in ChromaDB:

```bash
PYTHONPATH=. .venv/bin/python -m app.codebase_detective.cli index --repo /path/to/repository
```

Use `--rebuild` to clear and re-index from scratch.

### 3. Start a New Conversation

```bash
PYTHONPATH=. .venv/bin/python -m app.codebase_detective.cli chat --repo /path/to/repository --new-thread
```

The CLI prints your generated `Thread ID` (e.g. `conv_...`). Save this ID to resume the conversation after restarting.

### 4. Continue an Existing Conversation

```bash
PYTHONPATH=. .venv/bin/python -m app.codebase_detective.cli chat --repo /path/to/repository --thread-id <THREAD_ID>
```

The same `thread_id` restores previous messages, `tool_calls`, `tool_results`, and `evidence_refs` from SQLite. Different `thread_id`s remain isolated.

### 5. Inspect Saved Conversation State

```bash
PYTHONPATH=. .venv/bin/python -m app.codebase_detective.cli inspect --thread-id <THREAD_ID>
```

## Web UI (FastAPI + React Vite)

### Development Mode (Two Terminals)

1. Start the FastAPI backend:
```bash
cd ~/Projects/codebase-detective
source .venv/bin/activate
PYTHONPATH=. uvicorn app.codebase_detective.api:app --reload --port 8000
```

2. Start the React (Vite) frontend:
```bash
cd ~/Projects/codebase-detective/frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

### Production Single-Server Mode

Build the React app once and let FastAPI serve both `/api/*` and the static UI on port `8000`:
```bash
cd ~/Projects/codebase-detective/frontend && npm run build
cd ~/Projects/codebase-detective && PYTHONPATH=. .venv/bin/uvicorn app.codebase_detective.api:app --port 8000
```

Open `http://localhost:8000`.

## Key Capabilities

- **Repository Ingestion & Incremental Indexing** (`indexer.py`): Detects unchanged, modified, and deleted files; removes stale chunks from ChromaDB.
- **Semantic Retrieval & Conditional RAG** (`retriever.py`, `answerer.py`, `graph.py`): Evaluates retrieval distance, rewrites queries on low relevance, enforces context budgets, and validates citations against retrieved evidence.
- **Dynamic Tools & Governance** (`tool_registry.py`, `repository_tools.py`): Read-only `search_code`, `read_file`, `find_function`, and `find_references` tools with Pydantic input validation and standard JSON error envelopes.
- **Tool Execution & Evidence Tracking** (`tool_agent.py`): `ToolAgentState` records every `tool_call`, `tool_result`, and extracted `evidence_ref` with deduplication and provenance.
- **SQLite Checkpointing** (`checkpointer.py`): Context-managed `SqliteSaver` with `JsonPlusSerializer(pickle_fallback=False)` and restrictive file permissions.
- **Structured Observability** (`observability.py`): Secret-redacting JSON event logs.

## Running Automated Tests

### Offline Regression Suite (Default)

Runs all unit, integration, CLI, persistence, safety, and end-to-end tests using deterministic fake models:

```bash
PYTHONPATH=. .venv/bin/python tests/test_all.py
```

### Live Groq Integration Tests

```bash
RUN_LIVE_LLM_TESTS=1 PYTHONPATH=. .venv/bin/python tests/test_all.py
```

## Troubleshooting

- **`GROQ_API_KEY is missing`**: Set `GROQ_API_KEY` in `.env` before running `cli chat` or `RUN_LIVE_LLM_TESTS=1`.
- **`No module named 'app'`**: Run commands from the repository root with `PYTHONPATH=.`.
- **Stale search results after editing files**: Re-run `cli index --repo <path>` to incrementally update changed files.

## Current Limitations

- **Read-only release**: No file modification or shell execution tools are included; human-in-the-loop `interrupt()` approval is intentionally deferred until write operations are introduced.
- **Short-term memory only**: Persistence is scoped per `thread_id`; cross-thread long-term memory is not implemented.
- **SQLite concurrency**: Suitable for local development and single-user sessions; multi-worker production deployments should migrate to PostgreSQL checkpointing.
