# Codebase Detective — Architecture

## 1. Repository Ingestion & Incremental Indexing

```mermaid
flowchart LR
    Repo["Target Repository"] --> Scanner["scanner.py (scan_repository)"]
    Scanner -->|Excludes .git, .venv, .env, *.sqlite| Reader["file_reader.py (read_source_file + AST)"]
    Reader --> HashCheck{"Content Hash Changed?"}
    HashCheck -->|Unchanged| Skip["Skip Embedding"]
    HashCheck -->|New or Modified| Chunker["chunker.py (chunk_code_file)"]
    Chunker --> Embedder["embedder.py (CodeEmbedder 384-d)"]
    Embedder --> VectorStore["vector_store.py (ChromaDB upsert / delete stale)"]
```

## 2. RAG & Conditional Query-Rewrite Workflow (`graph.py`)

```mermaid
flowchart TD
    Start((START)) --> Retrieve["retrieve_code"]
    Retrieve --> Evaluate["evaluate_relevance"]
    Evaluate -->|Relevant| Answer["generate_answer (CodeAnswerer)"]
    Evaluate -->|Irrelevant & retries left| Rewrite["rewrite_query"]
    Rewrite -->|New query| Retrieve
    Rewrite -->|Rewrite failed| Insufficient["insufficient_evidence_response"]
    Evaluate -->|Retry limit reached| Insufficient
    Answer --> End((END))
    Insufficient --> End
```

## 3. Tool-Calling Agent, Evidence Tracking & SQLite Checkpointing (`tool_agent.py`)

```mermaid
flowchart TD
    User["User / CLI (Thread ID)"] --> Agent["agent (LLM + bound tools)"]
    Agent -->|tools_condition: tool calls| Tools["tools (ToolNode)"]
    Agent -->|tools_condition: final answer| End((END))
    Tools --> Record["record_tool_results (extract_evidence_refs + dedupe)"]
    Record --> Agent
    Agent -.->|Persist & Restore ToolAgentState| Checkpointer["checkpointer.py (SqliteSaver)"]
    Checkpointer --> DB[("checkpoints.sqlite")]
```

## 4. State & Safety Boundaries

- **Read-only tools**: `search_code`, `read_file`, `find_function`, `find_references` registered via `ToolRegistry` with Pydantic input validation and standard JSON envelopes.
- **Boundary & secret protection**: `read_source_file` and `scan_repository` reject path traversal, symlinks, `.env*`, keys/certificates, and SQLite/DB files.
- **Prompt-injection defense**: `SYSTEM_PROMPT` instructs the model to treat all repository content as untrusted data.
- **Persistent state (`ToolAgentState`)**: Accumulates `messages` (`add_messages`), `tool_calls`, `tool_results`, and `evidence_refs` (`operator.add`), isolated per `configurable.thread_id`.
