
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from dotenv import load_dotenv

from app.codebase_detective.scanner import scan_repository
from app.codebase_detective.file_reader import read_source_file
from app.codebase_detective.chunker import chunk_code_file
from app.codebase_detective.embedder import CodeEmbedder
from app.codebase_detective.vector_store import CodeVectorStore
from app.codebase_detective.retriever import (
    CodeRetriever,
    RetrievedCode,
)
from app.codebase_detective.answerer import CodeAnswerer
from app.codebase_detective.graph import build_codebase_graph


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def passed(message):
    print(f"[PASS] {message}")


def expect_exception(expected_error, function, description):
    try:
        function()
    except expected_error:
        passed(description)
    else:
        raise AssertionError(
            f"Expected {expected_error.__name__}: {description}"
        )


class StaticRetriever:
    """Returns the same controlled results on every search."""

    def __init__(self, results):
        self.results = results
        self.calls = 0

    def retrieve(self, question, top_k=5):
        self.calls += 1
        return self.results[:top_k]


class SequenceRetriever:
    """Returns different results for successive searches."""

    def __init__(self, result_batches):
        self.result_batches = result_batches
        self.calls = 0

    def retrieve(self, question, top_k=5):
        index = min(
            self.calls,
            len(self.result_batches) - 1,
        )

        self.calls += 1

        return self.result_batches[index][:top_k]


class StaticQueryRewriter:
    """Creates predictable new queries without calling Groq."""

    def __init__(self):
        self.calls = 0

    def rewrite(
        self,
        original_question,
        current_query,
        previous_queries,
        retrieved_code,
    ):
        self.calls += 1

        return (
            f"{original_question} "
            f"source code implementation attempt {self.calls}"
        )


class RepeatedQueryRewriter:
    """Simulates a rewriter that repeats the current query."""

    def __init__(self):
        self.calls = 0

    def rewrite(
        self,
        original_question,
        current_query,
        previous_queries,
        retrieved_code,
    ):
        self.calls += 1
        return current_query


class NeverCalledAnswerer:
    """Fails the test if the graph incorrectly calls the LLM."""

    def answer(self, question, retrieved_code):
        raise AssertionError(
            "Answerer should not run without relevant evidence."
        )


class StubAnswerer:
    """Returns a predictable answer without making an API request."""

    def answer(self, question, retrieved_code):

        references = [
            item.evidence_ref
            for item in retrieved_code
        ]

        return SimpleNamespace(
            answer="This is a test explanation based on retrieved code.",
            evidence_refs=references,
            insufficient_evidence=False,
        )


def run_all_tests():

    print("\n======================================")
    print("       CODEBASE DETECTIVE TESTS")
    print("======================================")

    # ----------------------------------
    # 1. REPOSITORY SCANNER
    # ----------------------------------

    print("\n===== 1. REPOSITORY SCANNER =====")

    summary = scan_repository(PROJECT_ROOT)

    scanner_file_found = any(
        file.path == "app/codebase_detective/scanner.py"
        for file in summary.files
    )

    assert scanner_file_found

    print("Directories:", summary.total_directories)
    print("Files:", summary.total_files)
    print("Languages:", summary.files_by_language)

    passed("Repository scanning")

    # ----------------------------------
    # 2. FILE READER
    # ----------------------------------

    print("\n===== 2. FILE READER =====")

    code_file = read_source_file(
        PROJECT_ROOT,
        "app/codebase_detective/scanner.py",
    )

    assert code_file.language == "Python"
    assert code_file.total_lines > 0
    assert code_file.parse_error is None

    symbol_names = [
        symbol.name
        for symbol in code_file.symbols
    ]

    assert "scan_repository" in symbol_names
    assert "is_sensitive_file" in symbol_names

    passed("Source reading and AST extraction")

    expect_exception(
        ValueError,
        lambda: read_source_file(
            PROJECT_ROOT,
            "../README.md",
        ),
        "Repository boundary protection",
    )

    # ----------------------------------
    # 3. CODE CHUNKER
    # ----------------------------------

    print("\n===== 3. CODE CHUNKER =====")

    chunks = chunk_code_file(
        code_file,
        max_lines=80,
        overlap_lines=10,
    )

    assert len(chunks) > 0

    assert all(
        chunk.content.strip()
        for chunk in chunks
    )

    assert len({
        chunk.chunk_id for chunk in chunks
    }) == len(chunks)

    passed("Code chunk generation")

    expect_exception(
        ValueError,
        lambda: chunk_code_file(
            code_file,
            max_lines=0,
        ),
        "Invalid chunk-size validation",
    )

    # ----------------------------------
    # 4. EMBEDDING ENGINE
    # ----------------------------------

    print("\n===== 4. EMBEDDING ENGINE =====")

    embedder = CodeEmbedder()

    embeddings = embedder.embed_chunks(chunks)

    assert embeddings.shape[0] == len(chunks)

    assert embeddings.shape[1] == (
        embedder.embedding_dimension
    )

    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5,
    )

    print(
        "Embedding dimensions:",
        embedder.embedding_dimension,
    )
    print("Embedding shape:", embeddings.shape)

    passed("Embedding generation and normalization")

    # ----------------------------------
    # 5. CHROMADB VECTOR STORE
    # ----------------------------------

    print("\n===== 5. CHROMADB VECTOR STORE =====")

    store = CodeVectorStore()

    stored_count = store.add_chunks(
        chunks,
        embeddings,
    )

    assert stored_count == len(chunks)

    count_after_first_insert = store.count()

    assert count_after_first_insert >= len(chunks)

    passed("Vector insertion")

    # Test idempotent indexing.
    store.add_chunks(
        chunks,
        embeddings,
    )

    assert store.count() == count_after_first_insert

    passed("Idempotent indexing")

    # Test persistence.
    persistent_store = CodeVectorStore(
        persist_directory=store.persist_directory,
    )

    assert persistent_store.count() == count_after_first_insert

    print(
        "Database records:",
        persistent_store.count(),
    )

    passed("Database persistence")

    # ----------------------------------
    # 6. SEMANTIC RETRIEVAL
    # ----------------------------------

    print("\n===== 6. SEMANTIC RETRIEVAL =====")

    retriever = CodeRetriever(
        embedder=embedder,
        vector_store=persistent_store,
    )

    question = (
        "Where does the application identify "
        "and exclude sensitive files?"
    )

    results = retriever.retrieve(
        question,
        top_k=5,
    )

    assert len(results) > 0

    assert all(
        result.evidence_ref
        for result in results
    )

    for result in results[:3]:
        print(
            result.evidence_ref,
            "| Distance:",
            round(result.distance, 4),
        )

    passed("Semantic code retrieval")

    expect_exception(
        ValueError,
        lambda: retriever.retrieve("   "),
        "Empty-query validation",
    )

    expect_exception(
        ValueError,
        lambda: retriever.retrieve(
            "Find payment validation",
            top_k=0,
        ),
        "Invalid top_k validation",
    )

    # ----------------------------------
    # 7. CONDITIONAL WORKFLOW + GROQ
    # ----------------------------------

    print("\n===== 7. CONDITIONAL LANGGRAPH WORKFLOW =====")

    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is missing from .env"
        )

    answerer = CodeAnswerer()

    # PATH A: Relevant evidence immediately.
    print("\n===== PATH A: RELEVANT EVIDENCE =====")

    normal_rewriter = StaticQueryRewriter()

    workflow = build_codebase_graph(
        retriever=retriever,
        answerer=answerer,
        query_rewriter=normal_rewriter,
    )

    graph_result = workflow.invoke(
        {
            "question": question,
            "top_k": 5,
        }
    )

    assert graph_result["is_relevant"] is True
    assert graph_result["relevant_code"]
    assert graph_result["retry_count"] == 0
    assert graph_result["answer"].strip()
    assert graph_result["insufficient_evidence"] is False

    valid_references = {
        (
            f"{item['source_path']}:"
            f"L{item['start_line']}-L{item['end_line']}"
        )
        for item in graph_result["relevant_code"]
    }

    assert set(
        graph_result["evidence_refs"]
    ).issubset(valid_references)

    print("Best distance:", graph_result["best_distance"])
    print("Answer:", graph_result["answer"])

    passed("Immediate relevant-evidence route")
    passed("Groq generation through LangGraph")
    passed("Evidence-reference validation")

    # Shared test data for retry scenarios.
    unrelated_code = RetrievedCode(
        chunk_id="test-unrelated-chunk",
        source_path="app/unrelated.py",
        language="Python",
        start_line=1,
        end_line=3,
        chunk_type="function",
        symbol="unrelated_function",
        content=(
            "def unrelated_function():\n"
            "    return 'unrelated information'"
        ),
        distance=0.95,
    )

    # PATH B: Initial search fails, later search succeeds.
    print("\n===== PATH B: RECOVERY AFTER RETRY =====")

    sequence_retriever = SequenceRetriever(
        [
            [unrelated_code],
            [results[0]],
        ]
    )

    recovery_rewriter = StaticQueryRewriter()

    recovery_graph = build_codebase_graph(
        retriever=sequence_retriever,
        answerer=StubAnswerer(),
        query_rewriter=recovery_rewriter,
    )

    recovery_result = recovery_graph.invoke(
        {
            "question": "Where is sensitive-file validation implemented?",
            "top_k": 5,
            "max_retries": 2,
        }
    )

    assert recovery_result["is_relevant"] is True
    assert recovery_result["retry_count"] == 1
    assert sequence_retriever.calls == 2
    assert recovery_rewriter.calls == 1
    assert len(recovery_result["query_history"]) == 2
    assert recovery_result["insufficient_evidence"] is False

    print("Search attempts:", sequence_retriever.calls)
    print("Rewrites:", recovery_rewriter.calls)
    print("Query history:", recovery_result["query_history"])

    passed("Query rewriting after failed retrieval")
    passed("Successful recovery after retry")

    # PATH C: Relevant evidence never found.
    print("\n===== PATH C: RETRY LIMIT REACHED =====")

    poor_retriever = StaticRetriever(
        [unrelated_code]
    )

    poor_rewriter = StaticQueryRewriter()

    poor_graph = build_codebase_graph(
        retriever=poor_retriever,
        answerer=NeverCalledAnswerer(),
        query_rewriter=poor_rewriter,
    )

    poor_result = poor_graph.invoke(
        {
            "question": "Where is payment validation implemented?",
            "top_k": 5,
            "max_retries": 2,
        }
    )

    assert poor_result["is_relevant"] is False
    assert poor_result["retry_count"] == 2
    assert poor_retriever.calls == 3
    assert poor_rewriter.calls == 2
    assert len(poor_result["query_history"]) == 3
    assert poor_result["insufficient_evidence"] is True

    print("Search attempts:", poor_retriever.calls)
    print("Rewrites:", poor_rewriter.calls)
    print("Final response:", poor_result["answer"])

    passed("Retry limit enforcement")
    passed("Fallback after unsuccessful retries")
    passed("Groq skipped for irrelevant evidence")

    # PATH D: No code found at all.
    print("\n===== PATH D: EMPTY RETRIEVAL =====")

    empty_retriever = StaticRetriever([])

    empty_rewriter = StaticQueryRewriter()

    empty_graph = build_codebase_graph(
        retriever=empty_retriever,
        answerer=NeverCalledAnswerer(),
        query_rewriter=empty_rewriter,
    )

    empty_result = empty_graph.invoke(
        {
            "question": "Find a feature that is not indexed.",
            "top_k": 5,
            "max_retries": 2,
        }
    )

    assert empty_result["retrieved_code"] == []
    assert empty_result["is_relevant"] is False
    assert empty_result["retry_count"] == 2
    assert empty_retriever.calls == 3
    assert empty_result["insufficient_evidence"] is True

    passed("Empty retrieval with retries")

    # PATH E: Query rewriter repeats an old query.
    print("\n===== PATH E: REPEATED QUERY PROTECTION =====")

    repeated_retriever = StaticRetriever(
        [unrelated_code]
    )

    repeated_rewriter = RepeatedQueryRewriter()

    repeated_graph = build_codebase_graph(
        retriever=repeated_retriever,
        answerer=NeverCalledAnswerer(),
        query_rewriter=repeated_rewriter,
    )

    repeated_result = repeated_graph.invoke(
        {
            "question": "Where is payment validation?",
            "top_k": 5,
            "max_retries": 2,
        }
    )

    assert repeated_result["rewrite_failed"] is True
    assert repeated_retriever.calls == 1
    assert repeated_rewriter.calls == 1
    assert repeated_result["insufficient_evidence"] is True

    passed("Repeated-query detection")
    passed("Safe termination after rewrite failure")

    # Validate retry configuration.
    expect_exception(
        ValueError,
        lambda: build_codebase_graph(
            retriever=StaticRetriever([]),
            answerer=NeverCalledAnswerer(),
            query_rewriter=StaticQueryRewriter(),
        ).invoke(
            {
                "question": "Test question",
                "max_retries": 99,
            }
        ),
        "Maximum retry configuration validation",
    )

    # ----------------------------------
    # FINAL SUMMARY
    # ----------------------------------

    print("\n======================================")
    print("       ALL TESTS PASSED")
    print("======================================")
    print("Codebase Detective pipeline verified.")


if __name__ == "__main__":
    run_all_tests()
