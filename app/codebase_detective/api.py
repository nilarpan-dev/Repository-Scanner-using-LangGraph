from contextlib import asynccontextmanager
import importlib.metadata
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from .checkpointer import (
    open_checkpointer,
    prepare_checkpoint_db_path,
)
from .embedder import create_embedder
from .file_reader import read_source_file
from .indexer import index_repository
from .observability import configure_logging, log_event
from .repo_fetcher import resolve_repository_path
from .repository_tools import create_codebase_tool_registry
from .retriever import CodeRetriever
from .scanner import scan_repository
from .tool_agent import (
    build_thread_config,
    build_tool_agent,
    create_thread_id,
    invoke_conversation,
    validate_thread_id,
)
from .vector_store import create_vector_store


# ==========================================
# REQUEST / RESPONSE MODELS
# ==========================================


class IndexRequest(BaseModel):
    repo_path: str = Field(min_length=1, description="Path to target repository.")
    rebuild: bool = Field(default=False, description="Clear and rebuild index.")


class ChatRequest(BaseModel):
    repo_path: str = Field(min_length=1, description="Path to target repository.")
    message: str = Field(min_length=1, description="User question.")
    thread_id: str | None = Field(
        default=None,
        description="Existing thread ID to continue, or omit to create a new thread.",
    )


# ==========================================
# SERIALIZATION HELPERS
# ==========================================


def _serialize_message(message: Any) -> dict[str, Any]:
    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, AIMessage):
        role = "assistant"
    elif isinstance(message, ToolMessage):
        role = "tool"
    else:
        role = message.__class__.__name__.lower()

    payload: dict[str, Any] = {
        "role": role,
        "content": str(getattr(message, "content", "")),
    }

    if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
        payload["tool_calls"] = message.tool_calls
    if isinstance(message, ToolMessage):
        payload["tool_name"] = getattr(message, "name", "")
        payload["tool_call_id"] = getattr(message, "tool_call_id", "")

    return payload


def _format_case_heading(text: str, max_len: int = 46) -> str:
    """Create a concise case-file heading from a conversation's opening query."""

    cleaned = " ".join(text.strip().rstrip("?!.").split())
    prefixes = (
        "can you please ",
        "could you please ",
        "please ",
        "can you ",
        "could you ",
        "tell me ",
        "show me ",
    )
    lowered = cleaned.lower()
    for prefix in prefixes:
        if lowered.startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break

    if not cleaned:
        return "Untitled Case"

    cleaned = cleaned[0].upper() + cleaned[1:]
    if len(cleaned) <= max_len:
        return cleaned

    truncated = cleaned[:max_len].rsplit(" ", 1)[0].rstrip(",;:")
    return (truncated or cleaned[:max_len]) + "..."


def _list_saved_threads(checkpointer: Any) -> list[dict[str, Any]]:
    """List distinct thread IDs stored in the checkpoint database."""

    conn: Any = getattr(checkpointer, "conn", None)
    if conn is None:
        return []

    try:
        if isinstance(conn, sqlite3.Connection):
            rows = conn.execute(
                "SELECT DISTINCT thread_id FROM checkpoints ORDER BY rowid DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC"
            ).fetchall()
    except Exception:
        return []

    threads: list[dict[str, Any]] = []
    for (thread_id,) in rows:
        preview = ""
        message_count = 0
        evidence_count = 0
        try:
            saved = checkpointer.get_tuple(build_thread_config(str(thread_id)))
            if saved is not None:
                values = saved.checkpoint.get("channel_values") or {}
                msgs = values.get("messages") or []
                message_count = len(msgs)
                evidence_count = len(values.get("evidence_refs") or [])
                for msg in msgs:
                    if isinstance(msg, HumanMessage):
                        preview = _format_case_heading(str(msg.content))
                        break
        except Exception:
            pass

        threads.append(
            {
                "thread_id": str(thread_id),
                "preview": preview or "Conversation",
                "message_count": message_count,
                "evidence_count": evidence_count,
            }
        )

    return threads


# ==========================================
# FASTAPI APPLICATION FACTORY
# ==========================================


def create_app(
    *,
    model: Any = None,
    db_path: str | Path | None = None,
    chroma_dir: str | Path | None = None,
) -> FastAPI:
    """
    Create the FastAPI application with a lifespan-managed SQLite
    checkpointer and reusable ChromaDB vector store.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        load_dotenv()
        log_event("api_startup")

        app.state.vector_store = create_vector_store(persist_directory=chroma_dir)
        app.state.embedder = None
        app.state.model = model
        app.state.agent_cache = {}
        app.state.db_path = db_path

        with open_checkpointer(db_path=db_path) as checkpointer:
            app.state.checkpointer = checkpointer
            yield

        log_event("api_shutdown")

    app = FastAPI(
        title="Codebase Detective API",
        description="Read-only AI software engineering assistant API.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_embedder():
        if app.state.embedder is None:
            app.state.embedder = create_embedder()
        return app.state.embedder

    def _get_or_build_agent(repo_path: str) -> Any:
        resolved_path = resolve_repository_path(repo_path)
        resolved_repo = str(resolved_path.expanduser().resolve())
        cache: dict[str, Any] = app.state.agent_cache
        if resolved_repo not in cache:
            retriever = CodeRetriever(
                embedder=_get_embedder(),
                vector_store=app.state.vector_store,
            )
            registry = create_codebase_tool_registry(
                repository_root=resolved_repo,
                retriever=retriever,
            )
            cache[resolved_repo] = build_tool_agent(
                registry=registry,
                model=app.state.model,
                checkpointer=app.state.checkpointer,
            )
        return cache[resolved_repo]

    @app.get("/api/health")
    def health(repo: str | None = Query(default=None)) -> dict[str, Any]:
        load_dotenv()
        packages = {}
        for pkg in (
            "langgraph",
            "langgraph-checkpoint-postgres",
            "psycopg",
            "pydantic",
            "groq",
            "fastapi",
        ):
            try:
                packages[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                packages[pkg] = "missing"

        checkpoint_info = (
            "postgresql"
            if os.getenv("DATABASE_URL", "").strip() and app.state.db_path is None
            else str(prepare_checkpoint_db_path(app.state.db_path))
        )
        repo_status: dict[str, Any] | None = None
        if repo:
            try:
                resolved_repo = resolve_repository_path(repo)
                summary = scan_repository(resolved_repo)
                repo_status = {
                    "root": summary.root,
                    "total_files": summary.total_files,
                    "files_by_language": summary.files_by_language,
                }
            except (FileNotFoundError, NotADirectoryError, ValueError) as error:
                raise HTTPException(status_code=400, detail=str(error)) from error

        return {
            "status": "ok",
            "python_version": sys.version.split()[0],
            "groq_api_key_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
            "cohere_api_key_configured": bool(os.getenv("COHERE_API_KEY", "").strip()),
            "checkpoint_db": checkpoint_info,
            "vector_store_dir": str(app.state.vector_store.persist_directory),
            "indexed_chunks": app.state.vector_store.count(),
            "packages": packages,
            "repository": repo_status,
        }

    @app.post("/api/index")
    def index_repo(request: IndexRequest) -> dict[str, Any]:
        try:
            resolved_repo = resolve_repository_path(
                request.repo_path,
                force_refresh=request.rebuild,
            )
            report = index_repository(
                repository_path=resolved_repo,
                vector_store=app.state.vector_store,
                embedder=_get_embedder(),
                rebuild=request.rebuild,
                progress_callback=lambda stage, msg: print(
                    f"[{stage}] {msg}", flush=True
                ),
            )
        except (FileNotFoundError, NotADirectoryError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(
                status_code=502,
                detail=f"Chat execution failed: {error}",
            ) from error

        return {
            "repo_root": report.repo_root,
            "total_scanned": report.total_scanned,
            "files_indexed": report.files_indexed,
            "files_unchanged": report.files_unchanged,
            "files_deleted": report.files_deleted,
            "files_skipped": report.files_skipped,
            "chunks_added": report.chunks_added,
            "chunks_deleted": report.chunks_deleted,
            "total_stored_chunks": report.total_stored_chunks,
            "duration_seconds": report.duration_seconds,
            "errors": report.errors,
        }

    @app.get("/api/threads")
    def list_threads() -> dict[str, Any]:
        return {
            "threads": _list_saved_threads(app.state.checkpointer),
        }

    @app.post("/api/threads")
    def create_thread() -> dict[str, str]:
        return {"thread_id": create_thread_id()}

    @app.delete("/api/threads/{thread_id}")
    def delete_thread(thread_id: str) -> dict[str, str]:
        try:
            validated_id = validate_thread_id(thread_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        app.state.checkpointer.delete_thread(validated_id)
        log_event("thread_deleted", thread_id=validated_id)
        return {"status": "deleted", "thread_id": validated_id}

    @app.get("/api/threads/{thread_id}")
    def get_thread_state(thread_id: str) -> dict[str, Any]:
        try:
            validated_id = validate_thread_id(thread_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        saved = app.state.checkpointer.get_tuple(build_thread_config(validated_id))
        if saved is None:
            return {
                "thread_id": validated_id,
                "checkpoint_id": None,
                "messages": [],
                "tool_calls": [],
                "tool_results": [],
                "evidence_refs": [],
            }

        values = saved.checkpoint.get("channel_values") or {}
        return {
            "thread_id": validated_id,
            "checkpoint_id": saved.checkpoint.get("id"),
            "messages": [
                _serialize_message(m) for m in (values.get("messages") or [])
            ],
            "tool_calls": values.get("tool_calls") or [],
            "tool_results": values.get("tool_results") or [],
            "evidence_refs": values.get("evidence_refs") or [],
        }

    @app.post("/api/chat")
    def chat(request: ChatRequest) -> dict[str, Any]:
        try:
            thread_id = (
                validate_thread_id(request.thread_id)
                if request.thread_id is not None
                else create_thread_id()
            )
            agent = _get_or_build_agent(request.repo_path)
            result = invoke_conversation(
                agent,
                request.message,
                thread_id=thread_id,
            )
        except (FileNotFoundError, NotADirectoryError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(
                status_code=502,
                detail=f"Chat execution failed: {error}",
            ) from error
        except RuntimeError as error:
            raise HTTPException(status_code=500, detail=str(error)) from error

        messages = result.get("messages") or []
        answer = str(messages[-1].content) if messages else ""

        return {
            "thread_id": thread_id,
            "answer": answer,
            "messages": [_serialize_message(m) for m in messages],
            "tool_calls": result.get("tool_calls") or [],
            "tool_results": result.get("tool_results") or [],
            "evidence_refs": result.get("evidence_refs") or [],
        }

    @app.get("/api/file")
    def read_file_preview(
        repo_path: str = Query(..., min_length=1),
        path: str = Query(..., min_length=1),
    ) -> dict[str, Any]:
        try:
            resolved_repo = resolve_repository_path(repo_path)
            code_file = read_source_file(resolved_repo, path)
        except (FileNotFoundError, NotADirectoryError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(
                status_code=502,
                detail=f"Chat execution failed: {error}",
            ) from error

        return {
            "relative_path": code_file.relative_path,
            "language": code_file.language,
            "total_lines": code_file.total_lines,
            "content": code_file.content,
        }

    frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if frontend_dist.exists() and frontend_dist.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=str(frontend_dist), html=True),
            name="frontend",
        )

    return app


app = create_app()
