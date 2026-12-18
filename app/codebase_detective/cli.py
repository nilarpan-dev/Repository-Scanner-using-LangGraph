import argparse
import importlib.metadata
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from dotenv import load_dotenv

from .checkpointer import (
    open_sqlite_checkpointer,
    prepare_checkpoint_db_path,
    resolve_checkpoint_db_path,
)
from .embedder import CodeEmbedder
from .indexer import index_repository
from .observability import configure_logging, log_event
from .repository_tools import create_codebase_tool_registry
from .retriever import CodeRetriever
from .scanner import scan_repository
from .tool_agent import (
    build_thread_config,
    create_persistent_tool_agent,
    create_thread_id,
    invoke_conversation,
    validate_thread_id,
)
from .vector_store import CodeVectorStore, DEFAULT_DB_PATH


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codebase-detective",
        description=(
            "Codebase Detective — Read-only AI software engineering assistant "
            "for repository indexing, investigation, and persistent Q&A."
        ),
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. index
    index_parser = subparsers.add_parser(
        "index",
        help="Scan, chunk, embed, and index a repository into ChromaDB.",
    )
    index_parser.add_argument(
        "--repo",
        required=True,
        help="Path to the target repository.",
    )
    index_parser.add_argument(
        "--db-dir",
        default=None,
        help=f"ChromaDB persist directory (default: {DEFAULT_DB_PATH}).",
    )
    index_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear existing index and rebuild from scratch.",
    )

    # 2. chat
    chat_parser = subparsers.add_parser(
        "chat",
        help="Start a new conversation or continue an existing thread.",
    )
    chat_parser.add_argument(
        "--repo",
        required=True,
        help="Path to the target repository.",
    )
    thread_group = chat_parser.add_mutually_exclusive_group(required=True)
    thread_group.add_argument(
        "--new-thread",
        action="store_true",
        help="Start a new conversation with a generated thread ID.",
    )
    thread_group.add_argument(
        "--thread-id",
        help="Continue an existing conversation using its thread ID.",
    )
    chat_parser.add_argument(
        "--checkpoint-db",
        default=None,
        help="Path to SQLite checkpoint database.",
    )
    chat_parser.add_argument(
        "--db-dir",
        default=None,
        help=f"ChromaDB persist directory (default: {DEFAULT_DB_PATH}).",
    )
    chat_parser.add_argument(
        "--message",
        default=None,
        help="Optional single message to send non-interactively.",
    )

    # 3. inspect
    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect saved conversation state and evidence for a thread ID.",
    )
    inspect_parser.add_argument(
        "--thread-id",
        required=True,
        help="Conversation thread ID to inspect.",
    )
    inspect_parser.add_argument(
        "--checkpoint-db",
        default=None,
        help="Path to SQLite checkpoint database.",
    )

    # 4. health
    health_parser = subparsers.add_parser(
        "health",
        help="Verify environment, dependencies, databases, and repository access.",
    )
    health_parser.add_argument(
        "--repo",
        default=None,
        help="Optional repository path to verify read access.",
    )
    health_parser.add_argument(
        "--checkpoint-db",
        default=None,
        help="Path to SQLite checkpoint database.",
    )
    health_parser.add_argument(
        "--db-dir",
        default=None,
        help=f"ChromaDB persist directory (default: {DEFAULT_DB_PATH}).",
    )

    return parser


def _handle_index(args: argparse.Namespace) -> int:
    store = CodeVectorStore(
        persist_directory=args.db_dir or DEFAULT_DB_PATH
    )
    report = index_repository(
        repository_path=args.repo,
        vector_store=store,
        rebuild=args.rebuild,
        progress_callback=lambda stage, msg: print(f"[{stage}] {msg}"),
    )

    print("\nIndexing Summary")
    print("----------------")
    print(f"Repository:          {report.repo_root}")
    print(f"Scanned files:       {report.total_scanned}")
    print(f"Files indexed:       {report.files_indexed}")
    print(f"Files unchanged:     {report.files_unchanged}")
    print(f"Files deleted:       {report.files_deleted}")
    print(f"Files skipped:       {report.files_skipped}")
    print(f"Chunks added:        {report.chunks_added}")
    print(f"Chunks deleted:      {report.chunks_deleted}")
    print(f"Total stored chunks: {report.total_stored_chunks}")
    print(f"Duration (s):        {report.duration_seconds}")
    if report.errors:
        print(f"Errors ({len(report.errors)}):")
        for err in report.errors[:10]:
            print(f"  - {err}")
    return 0


def _print_turn_output(result: dict[str, Any]) -> None:
    messages = result.get("messages") or []
    if messages:
        print(f"\nAssistant> {messages[-1].content}")
    evidence_refs = result.get("evidence_refs") or []
    if evidence_refs:
        unique_refs = list(
            dict.fromkeys(
                item["evidence_ref"]
                for item in evidence_refs
                if isinstance(item, dict) and item.get("evidence_ref")
            )
        )
        if unique_refs:
            print("Evidence:")
            for ref in unique_refs[-10:]:
                print(f"  - {ref}")


def _handle_chat(
    args: argparse.Namespace,
    model: Any = None,
) -> int:
    thread_id = (
        create_thread_id()
        if args.new_thread
        else validate_thread_id(args.thread_id)
    )

    store = CodeVectorStore(
        persist_directory=args.db_dir or DEFAULT_DB_PATH
    )
    retriever = CodeRetriever(vector_store=store)
    registry = create_codebase_tool_registry(
        repository_root=args.repo,
        retriever=retriever,
    )

    print(f"Thread ID: {thread_id}")
    print(f"Checkpoint DB: {resolve_checkpoint_db_path(args.checkpoint_db)}")

    with create_persistent_tool_agent(
        registry=registry,
        model=model,
        db_path=args.checkpoint_db,
    ) as agent:
        if args.message is not None:
            if not args.message.strip():
                raise ValueError("Message cannot be empty.")
            result = invoke_conversation(
                agent,
                args.message,
                thread_id=thread_id,
            )
            _print_turn_output(result)
            return 0

        print("Type your question, or 'exit' / Ctrl+C to quit.")
        while True:
            try:
                user_input = input("\nYou> ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nClosing conversation cleanly.")
                break

            if not user_input:
                print("Please enter a non-empty question.")
                continue

            if user_input.lower() in {"exit", "quit"}:
                print("Closing conversation cleanly.")
                break

            result = invoke_conversation(
                agent,
                user_input,
                thread_id=thread_id,
            )
            _print_turn_output(result)

    return 0


def _handle_inspect(args: argparse.Namespace) -> int:
    thread_id = validate_thread_id(args.thread_id)
    config = build_thread_config(thread_id)

    with open_sqlite_checkpointer(db_path=args.checkpoint_db) as checkpointer:
        saved = checkpointer.get_tuple(config)
        if saved is None:
            print(f"No checkpoint found for thread_id '{thread_id}'.")
            return 1

        values = saved.checkpoint.get("channel_values") or {}
        messages = values.get("messages") or []
        tool_calls = values.get("tool_calls") or []
        tool_results = values.get("tool_results") or []
        evidence_refs = values.get("evidence_refs") or []

        print(f"Thread ID:      {thread_id}")
        print(f"Checkpoint ID:  {saved.checkpoint.get('id')}")
        print(f"Messages:       {len(messages)}")
        print(f"Tool calls:     {len(tool_calls)}")
        print(f"Tool results:   {len(tool_results)}")
        print(f"Evidence refs:  {len(evidence_refs)}")

        if messages:
            print("\nRecent Messages:")
            for msg in messages[-6:]:
                role = msg.__class__.__name__.replace("Message", "")
                content = str(getattr(msg, "content", ""))[:200]
                print(f"  [{role}] {content}")

        if evidence_refs:
            print("\nEvidence References:")
            for item in evidence_refs:
                if isinstance(item, dict):
                    print(
                        f"  - {item.get('evidence_ref')} "
                        f"(tool={item.get('tool_name')}, call={item.get('tool_call_id')})"
                    )
    return 0


def _handle_health(args: argparse.Namespace) -> int:
    load_dotenv()

    print("Codebase Detective Health Check")
    print("-------------------------------")
    print(f"Python:         {sys.version.split()[0]}")

    packages = (
        "langgraph",
        "langgraph-checkpoint-sqlite",
        "chromadb",
        "pydantic",
        "sentence-transformers",
        "groq",
    )
    for pkg in packages:
        try:
            ver = importlib.metadata.version(pkg)
            print(f"Package {pkg}: {ver}")
        except importlib.metadata.PackageNotFoundError:
            print(f"Package {pkg}: MISSING")
            return 1

    has_groq_key = bool(os.getenv("GROQ_API_KEY", "").strip())
    print(f"GROQ_API_KEY:   {'configured' if has_groq_key else 'missing'}")

    ckpt_path = prepare_checkpoint_db_path(args.checkpoint_db)
    print(f"Checkpoint DB:  {ckpt_path} (accessible)")

    store = CodeVectorStore(
        persist_directory=args.db_dir or DEFAULT_DB_PATH
    )
    print(f"Vector store:   {store.persist_directory} ({store.count()} chunks)")

    if args.repo:
        summary = scan_repository(args.repo)
        print(f"Repository:     {summary.root} ({summary.total_files} files)")

    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    model: Any = None,
) -> int:
    """CLI entry point for Codebase Detective."""

    configure_logging()
    log_event("application_startup")

    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "index":
            return _handle_index(args)
        if args.command == "chat":
            return _handle_chat(args, model=model)
        if args.command == "inspect":
            return _handle_inspect(args)
        if args.command == "health":
            return _handle_health(args)
        parser.print_help()
        return 1
    except (ValueError, FileNotFoundError, NotADirectoryError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
