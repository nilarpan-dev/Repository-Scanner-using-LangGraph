
import json
import os
import sqlite3
import tempfile

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from langgraph.graph import (
    StateGraph,
    START,
    END,
    MessagesState,
)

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

from app.codebase_detective.tool_registry import ToolRegistry

from app.codebase_detective.repository_tools import (
    create_codebase_tool_registry,
)

from app.codebase_detective.tool_agent import (
    SYSTEM_PROMPT,
    ToolAgentState,
    build_thread_config,
    build_tool_agent,
    create_persistent_tool_agent,
    create_thread_id,
    extract_evidence_refs,
    invoke_conversation,
    record_tool_results,
    validate_citations,
    validate_thread_id,
)
from app.codebase_detective.api import create_app
from app.codebase_detective.cli import main as cli_main
from app.codebase_detective.indexer import index_repository
from app.codebase_detective.observability import _sanitize_value


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ==========================================
# HELPER FUNCTIONS
# ==========================================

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


# ==========================================
# TEST DOUBLES
# ==========================================

class StaticRetriever:
    """Returns controlled retrieval results."""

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
    """Generates predictable queries without calling Groq."""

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
    """Raises an error if the LLM is called unexpectedly."""

    def answer(self, question, retrieved_code):
        raise AssertionError(
            "Answerer should not run without relevant evidence."
        )


class StubAnswerer:
    """Returns a predictable answer without using Groq."""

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


class DummyToolInput(BaseModel):
    """Input schema for testing dynamic tool registration."""

    value: int = Field(gt=0)


class FakeToolCallingModel:
    """
    Simulates an LLM that requests a tool and then
    generates a final answer.

    No real Groq API request is made.
    """

    def __init__(self):
        self.registered_tools = []
        self.calls = 0

    def bind_tools(self, tools):
        self.registered_tools = tools
        return self

    def invoke(self, messages):

        self.calls += 1
        last_message = messages[-1]

        # First invocation: request a tool.
        if isinstance(last_message, HumanMessage):

            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "find_function",
                        "args": {
                            "function_name": "scan_repository",
                            "path": (
                                "app/codebase_detective/scanner.py"
                            ),
                        },
                        "id": "test_tool_call_1",
                        "type": "tool_call",
                    }
                ],
            )

        # Second invocation: generate final response.
        if isinstance(last_message, ToolMessage):

            return AIMessage(
                content=(
                    "I found scan_repository in "
                    "app/codebase_detective/scanner.py."
                )
            )

        raise AssertionError(
            "Unexpected message type in fake model."
        )


class ScriptedToolCallingModel:
    """
    Fake model that returns a predetermined sequence of AIMessages
    across multiple agent-tool cycles without calling Groq.
    """

    def __init__(self, responses):
        self._responses = list(responses)
        self.registered_tools = []
        self.calls = 0

    def bind_tools(self, tools):
        self.registered_tools = tools
        return self

    def invoke(self, messages):
        if self.calls >= len(self._responses):
            raise AssertionError(
                f"ScriptedToolCallingModel exhausted after {self.calls} calls."
            )

        response = self._responses[self.calls]
        self.calls += 1
        return response


class ContextInspectingFakeModel:
    """
    Fake model that records all received message histories and
    answers based on prior conversation context.
    """

    def __init__(self, responder):
        self._responder = responder
        self.registered_tools = []
        self.received_histories = []

    def bind_tools(self, tools):
        self.registered_tools = tools
        return self

    def invoke(self, messages):
        self.received_histories.append(list(messages))
        return self._responder(list(messages))


# ==========================================
# MAIN TEST RUNNER
# ==========================================

def run_all_tests():

    print("\n======================================")
    print("       CODEBASE DETECTIVE TESTS")
    print("======================================")

    # --------------------------------------
    # 1. REPOSITORY SCANNER
    # --------------------------------------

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

    # --------------------------------------
    # 2. FILE READER
    # --------------------------------------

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

    # --------------------------------------
    # 3. CODE CHUNKER
    # --------------------------------------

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

    # --------------------------------------
    # 4. EMBEDDING ENGINE
    # --------------------------------------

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

    # --------------------------------------
    # 5. CHROMADB VECTOR STORE
    # --------------------------------------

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

    # Idempotency test.
    store.add_chunks(
        chunks,
        embeddings,
    )

    assert store.count() == count_after_first_insert

    passed("Idempotent indexing")

    # Persistence test.
    persistent_store = CodeVectorStore(
        persist_directory=store.persist_directory,
    )

    assert persistent_store.count() == count_after_first_insert

    print(
        "Database records:",
        persistent_store.count(),
    )

    passed("Database persistence")

    # --------------------------------------
    # 6. SEMANTIC RETRIEVAL
    # --------------------------------------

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

    # --------------------------------------
    # 7. CONDITIONAL LANGGRAPH WORKFLOW
    # --------------------------------------

    print("\n===== 7. CONDITIONAL LANGGRAPH WORKFLOW =====")

    run_live_llm = os.getenv("RUN_LIVE_LLM_TESTS", "").strip() == "1"

    if run_live_llm:
        load_dotenv()

        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError(
                "GROQ_API_KEY is missing from .env"
            )

        answerer = CodeAnswerer()
    else:
        answerer = StubAnswerer()

    # PATH A: Relevant evidence.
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

    print("\nEvidence references:")

    for reference in graph_result["evidence_refs"]:
        print(reference)

    passed("Immediate relevant-evidence route")
    if run_live_llm:
        passed("Groq generation through LangGraph")
    else:
        print("[SKIP] Live Groq generation (set RUN_LIVE_LLM_TESTS=1 to enable)")
    passed("Evidence-reference validation")

    # Shared unrelated test data.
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

    # PATH B: Initial search fails, retry succeeds.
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
            "question": (
                "Where is sensitive-file validation implemented?"
            ),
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

    # PATH C: All retries fail.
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

    # PATH D: No retrieved code.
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
    assert empty_result["evidence_refs"] == []

    passed("Empty retrieval with retries")

    # PATH E: Repeated query protection.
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

    # --------------------------------------
    # 8. TOOL REGISTRY + PYDANTIC
    # --------------------------------------

    print("\n===== 8. TOOL REGISTRY =====")

    dummy_registry = ToolRegistry()

    def multiply_value(value: int):
        return {"result": value * 2}

    dummy_tool = dummy_registry.register_tool(
        name="multiply_value",
        description="Multiply a positive integer by two.",
        input_model=DummyToolInput,
        function=multiply_value,
    )

    assert dummy_registry.count() == 1

    assert "multiply_value" in (
        dummy_registry.get_tool_names()
    )

    passed("Dynamic tool registration")

    # Test successful execution.
    success_response = json.loads(
        dummy_tool.invoke({"value": 5})
    )

    assert success_response["status"] == "success"
    assert success_response["data"]["result"] == 10

    passed("Tool execution with validated arguments")

    # Test Pydantic validation failure.
    validation_response = json.loads(
        dummy_tool.invoke({"value": 0})
    )

    assert validation_response["status"] == "error"

    assert (
        validation_response["error"]["code"]
        == "TOOL_VALIDATION_ERROR"
    )

    passed("Standardized Pydantic validation error")

    # Test tool execution failure.
    def failing_tool(value: int):
        raise RuntimeError("Simulated tool failure")

    failed_tool = dummy_registry.register_tool(
        name="failing_tool",
        description="Tool used to test execution errors.",
        input_model=DummyToolInput,
        function=failing_tool,
    )

    execution_response = json.loads(
        failed_tool.invoke({"value": 5})
    )

    assert execution_response["status"] == "error"

    assert (
        execution_response["error"]["code"]
        == "TOOL_EXECUTION_ERROR"
    )

    passed("Standardized execution error")

    # Test tool removal.
    assert dummy_registry.remove_tool("multiply_value") is True

    assert "multiply_value" not in (
        dummy_registry.get_tool_names()
    )

    assert dummy_registry.remove_tool("unknown_tool") is False

    passed("Dynamic tool removal")

    # --------------------------------------
    # 9. REPOSITORY TOOL REGISTRY
    # --------------------------------------

    print("\n===== 9. REPOSITORY TOOLS =====")

    repository_registry = create_codebase_tool_registry(
        repository_root=PROJECT_ROOT,
        retriever=retriever,
    )

    expected_tools = {
        "search_code",
        "read_file",
        "find_function",
        "find_references",
    }

    assert set(
        repository_registry.get_tool_names()
    ) == expected_tools

    print(
        "Registered tools:",
        repository_registry.get_tool_names(),
    )

    passed("Four repository tools registered")

    # Test search tool.
    search_tool = repository_registry.get_tool(
        "search_code"
    )

    search_response = json.loads(
        search_tool.invoke(
            {
                "query": "sensitive files and credentials",
                "top_k": 3,
            }
        )
    )

    assert search_response["status"] == "success"

    passed("Search code tool")

    # Test read file tool.
    read_tool = repository_registry.get_tool(
        "read_file"
    )

    read_response = json.loads(
        read_tool.invoke(
            {
                "path": "app/codebase_detective/scanner.py",
                "max_chars": 4000,
            }
        )
    )

    assert read_response["status"] == "success"

    assert "scan_repository" in (
        read_response["data"]["content"]
    )

    passed("Read file tool")

    # Test find function tool.
    function_tool = repository_registry.get_tool(
        "find_function"
    )

    function_response = json.loads(
        function_tool.invoke(
            {
                "function_name": "scan_repository",
                "path": "app/codebase_detective/scanner.py",
            }
        )
    )

    assert function_response["status"] == "success"

    assert len(
        function_response["data"]
    ) > 0

    passed("Find function tool")

    # Test find references tool.
    reference_tool = repository_registry.get_tool(
        "find_references"
    )

    reference_response = json.loads(
        reference_tool.invoke(
            {
                "symbol": "scan_repository",
                "max_results": 10,
            }
        )
    )

    assert reference_response["status"] == "success"

    assert len(
        reference_response["data"]["references"]
    ) > 0

    passed("Find references tool")

    # --------------------------------------
    # 10. LANGGRAPH TOOLNODE
    # --------------------------------------

    print("\n===== 10. LANGGRAPH TOOLNODE =====")

    from langgraph.prebuilt import ToolNode

    tools = repository_registry.get_tools()

    # Create ToolNode.
    tool_node = ToolNode(
        tools,
        handle_tool_errors=True,
    )

    # IMPORTANT:
    # ToolNode executes inside a compiled graph.
    # This provides its required LangGraph runtime context.

    tool_test_workflow = StateGraph(MessagesState)

    tool_test_workflow.add_node(
        "tools",
        tool_node,
    )

    tool_test_workflow.add_edge(
        START,
        "tools",
    )

    tool_test_workflow.add_edge(
        "tools",
        END,
    )

    compiled_tool_test = tool_test_workflow.compile()

    # Test valid tool call.
    simulated_ai_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "find_function",
                "args": {
                    "function_name": "scan_repository",
                    "path": "app/codebase_detective/scanner.py",
                },
                "id": "manual_tool_test",
                "type": "tool_call",
            }
        ],
    )

    tool_node_result = compiled_tool_test.invoke(
        {
            "messages": [
                simulated_ai_message
            ]
        }
    )

    tool_message = tool_node_result["messages"][-1]

    assert isinstance(tool_message, ToolMessage)

    tool_payload = json.loads(
        tool_message.content
    )

    assert tool_payload["status"] == "success"
    assert tool_message.name == "find_function"

    passed("ToolNode executes requested Python function")

    # Test invalid tool arguments.
    invalid_ai_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_code",
                "args": {
                    "query": "x",
                    "top_k": 99,
                },
                "id": "invalid_tool_test",
                "type": "tool_call",
            }
        ],
    )

    invalid_tool_result = compiled_tool_test.invoke(
        {
            "messages": [
                invalid_ai_message
            ]
        }
    )

    invalid_tool_message = (
        invalid_tool_result["messages"][-1]
    )

    assert isinstance(invalid_tool_message, ToolMessage)

    invalid_payload = json.loads(
        invalid_tool_message.content
    )

    assert invalid_payload["status"] == "error"

    assert (
        invalid_payload["error"]["code"]
        == "TOOL_VALIDATION_ERROR"
    )

    passed("ToolNode handles Pydantic validation errors")

    # --------------------------------------
    # 11. LANGGRAPH TOOL-CALLING AGENT
    # --------------------------------------

    print("\n===== 11. LANGGRAPH TOOL AGENT =====")

    fake_model = FakeToolCallingModel()

    tool_agent = build_tool_agent(
        registry=repository_registry,
        model=fake_model,
    )

    agent_result = tool_agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Find the scan_repository function "
                        "in scanner.py."
                    )
                )
            ]
        },
        config={
            "recursion_limit": 8,
        },
    )

    messages = agent_result["messages"]

    # Confirm that the AI requested a tool.
    tool_messages = [
        message
        for message in messages
        if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1

    # Confirm successful tool execution.
    executed_payload = json.loads(
        tool_messages[0].content
    )

    assert executed_payload["status"] == "success"
    assert tool_messages[0].name == "find_function"

    # Confirm the LLM was called again after tool execution.
    assert fake_model.calls == 2

    # Confirm final response.
    assert isinstance(messages[-1], AIMessage)

    assert "scan_repository" in messages[-1].content

    print("Agent model calls:", fake_model.calls)
    print("Tool executed:", tool_messages[0].name)
    print("Final response:", messages[-1].content)

    passed("LLM tool request and ToolNode execution loop")
    passed("Tool result returned to the agent")
    passed("Final response after tool execution")

    # --------------------------------------
    # 12. TOOL EXECUTION TRACKING & EVIDENCE (SESSION 14)
    # --------------------------------------

    print("\n===== 12. TOOL EXECUTION TRACKING & EVIDENCE (SESSION 14) =====")

    # Helper unit checks for nested evidence extraction.
    nested_payload = {
        "status": "success",
        "data": {
            "matches": [
                {"file": "scanner.py", "evidence_ref": "scanner.py:L10-L25"},
                {"file": "retriever.py", "evidence_ref": "retriever.py:L40-L55"},
                {"file": "empty.py", "evidence_ref": ""},
                {"file": "none.py", "evidence_ref": None},
                {"file": "dup.py", "evidence_ref": "scanner.py:L10-L25"},
            ],
            "nested": {
                "deep": [
                    {"evidence_ref": "graph.py:L1-L20"},
                ]
            },
        },
        "error": None,
    }
    assert extract_evidence_refs(nested_payload) == [
        "scanner.py:L10-L25",
        "retriever.py:L40-L55",
        "graph.py:L1-L20",
    ]
    passed("Nested evidence_ref extraction helper")

    # Test A: Successful tool execution.
    test_a_result = tool_agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Find scan_repository in scanner.py."
                )
            ]
        },
        config={"recursion_limit": 8},
    )

    assert len(test_a_result["tool_calls"]) == 1
    assert test_a_result["tool_calls"][0]["tool_call_id"] == "test_tool_call_1"
    assert test_a_result["tool_calls"][0]["tool_name"] == "find_function"
    assert test_a_result["tool_calls"][0]["arguments"] == {
        "function_name": "scan_repository",
        "path": "app/codebase_detective/scanner.py",
    }

    assert len(test_a_result["tool_results"]) == 1
    assert test_a_result["tool_results"][0]["record_id"] == "test_tool_call_1"
    assert test_a_result["tool_results"][0]["tool_call_id"] == "test_tool_call_1"
    assert test_a_result["tool_results"][0]["tool_name"] == "find_function"
    assert test_a_result["tool_results"][0]["status"] == "success"
    assert test_a_result["tool_results"][0]["result"]["status"] == "success"

    assert len(test_a_result["evidence_refs"]) >= 1
    assert test_a_result["evidence_refs"][0]["tool_call_id"] == "test_tool_call_1"
    assert test_a_result["evidence_refs"][0]["tool_name"] == "find_function"
    assert "app/codebase_detective/scanner.py:" in (
        test_a_result["evidence_refs"][0]["evidence_ref"]
    )
    passed("Test A: Successful tool execution tracked with evidence")

    # Test B: Failed tool execution.
    class FailingToolInput(BaseModel):
        target: str = Field(min_length=1)

    def failing_tool(target: str):
        raise RuntimeError(f"Simulated failure for {target}")

    test_b_registry = ToolRegistry()
    test_b_registry.register_tool(
        name="failing_tool",
        description="Always raises an error for testing.",
        input_model=FailingToolInput,
        function=failing_tool,
    )

    test_b_model = ScriptedToolCallingModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "failing_tool",
                        "args": {"target": "scanner.py"},
                        "id": "call_fail_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The tool failed, so I cannot answer."),
        ]
    )

    test_b_agent = build_tool_agent(
        registry=test_b_registry,
        model=test_b_model,
    )
    test_b_result = test_b_agent.invoke(
        {"messages": [HumanMessage(content="Run failing tool.")]},
        config={"recursion_limit": 8},
    )

    assert len(test_b_result["tool_calls"]) == 1
    assert test_b_result["tool_calls"][0]["tool_name"] == "failing_tool"
    assert len(test_b_result["tool_results"]) == 1
    assert test_b_result["tool_results"][0]["status"] == "error"
    assert test_b_result["tool_results"][0]["result"]["status"] == "error"
    assert (
        test_b_result["tool_results"][0]["result"]["error"]["code"]
        == "TOOL_EXECUTION_ERROR"
    )
    assert test_b_result["evidence_refs"] == []
    passed("Test B: Failed tool execution tracked without evidence")

    # Test C: Validation failure.
    test_c_model = ScriptedToolCallingModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_code",
                        "args": {"query": "x", "top_k": 99},
                        "id": "call_validation_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Validation failed for search_code."),
        ]
    )

    test_c_agent = build_tool_agent(
        registry=repository_registry,
        model=test_c_model,
    )
    test_c_result = test_c_agent.invoke(
        {"messages": [HumanMessage(content="Invalid search.")]},
        config={"recursion_limit": 8},
    )

    test_c_tool_messages = [
        m for m in test_c_result["messages"] if isinstance(m, ToolMessage)
    ]
    assert len(test_c_tool_messages) == 1
    assert test_c_tool_messages[0].tool_call_id == "call_validation_1"
    test_c_payload = json.loads(test_c_tool_messages[0].content)
    assert test_c_payload["error"]["code"] == "TOOL_VALIDATION_ERROR"

    assert len(test_c_result["tool_results"]) == 1
    assert test_c_result["tool_results"][0]["status"] == "error"
    assert (
        test_c_result["tool_results"][0]["result"]["error"]["code"]
        == "TOOL_VALIDATION_ERROR"
    )
    assert test_c_result["evidence_refs"] == []
    passed("Test C: Validation failure tracked and ToolMessage preserved")

    # Test D: Multiple tool calls in one LLM response.
    test_d_model = ScriptedToolCallingModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "find_function",
                        "args": {
                            "function_name": "scan_repository",
                            "path": "app/codebase_detective/scanner.py",
                        },
                        "id": "call_multi_1",
                        "type": "tool_call",
                    },
                    {
                        "name": "find_references",
                        "args": {
                            "symbol": "scan_repository",
                            "max_results": 3,
                        },
                        "id": "call_multi_2",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="Combined findings from both tools."),
        ]
    )

    test_d_agent = build_tool_agent(
        registry=repository_registry,
        model=test_d_model,
    )
    test_d_result = test_d_agent.invoke(
        {"messages": [HumanMessage(content="Locate and trace scan_repository.")]},
        config={"recursion_limit": 8},
    )

    assert len(test_d_result["tool_calls"]) == 2
    assert {c["tool_call_id"] for c in test_d_result["tool_calls"]} == {
        "call_multi_1",
        "call_multi_2",
    }
    assert len(test_d_result["tool_results"]) == 2
    assert all(r["status"] == "success" for r in test_d_result["tool_results"])

    evidence_call_ids = {
        e["tool_call_id"] for e in test_d_result["evidence_refs"]
    }
    assert evidence_call_ids == {"call_multi_1", "call_multi_2"}
    passed("Test D: Multiple tool calls in one response tracked")

    # Test E: Multiple execution cycles.
    test_e_model = ScriptedToolCallingModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "find_function",
                        "args": {
                            "function_name": "scan_repository",
                            "path": "app/codebase_detective/scanner.py",
                        },
                        "id": "call_cycle_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "find_references",
                        "args": {
                            "symbol": "scan_repository",
                            "max_results": 2,
                        },
                        "id": "call_cycle_2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Completed multi-cycle investigation."),
        ]
    )

    test_e_agent = build_tool_agent(
        registry=repository_registry,
        model=test_e_model,
    )
    test_e_result = test_e_agent.invoke(
        {"messages": [HumanMessage(content="Investigate scan_repository.")]},
        config={"recursion_limit": 10},
    )

    assert test_e_model.calls == 3
    assert [c["tool_call_id"] for c in test_e_result["tool_calls"]] == [
        "call_cycle_1",
        "call_cycle_2",
    ]
    assert [r["tool_call_id"] for r in test_e_result["tool_results"]] == [
        "call_cycle_1",
        "call_cycle_2",
    ]
    assert {e["tool_call_id"] for e in test_e_result["evidence_refs"]} == {
        "call_cycle_1",
        "call_cycle_2",
    }
    passed("Test E: Multiple execution cycles accumulate state")

    # Test F: Duplicate prevention.
    dup_payload = json.dumps(
        {
            "status": "success",
            "data": [
                {"evidence_ref": "scanner.py:L10-L20"},
                {"evidence_ref": "scanner.py:L10-L20"},
            ],
            "error": None,
        }
    )
    dup_state: ToolAgentState = {
        "messages": [
            ToolMessage(
                content=dup_payload,
                name="find_function",
                tool_call_id="call_dup_1",
            ),
            ToolMessage(
                content=dup_payload,
                name="find_function",
                tool_call_id="call_dup_1",
            ),
            ToolMessage(
                content=dup_payload,
                name="search_code",
                tool_call_id="call_dup_2",
            ),
        ],
        "tool_calls": [],
        "tool_results": [],
        "evidence_refs": [],
    }
    dup_update = record_tool_results(dup_state)
    assert len(dup_update["tool_results"]) == 2
    assert [r["tool_call_id"] for r in dup_update["tool_results"]] == [
        "call_dup_1",
        "call_dup_2",
    ]
    assert dup_update["evidence_refs"] == [
        {
            "tool_call_id": "call_dup_1",
            "tool_name": "find_function",
            "evidence_ref": "scanner.py:L10-L20",
        },
        {
            "tool_call_id": "call_dup_2",
            "tool_name": "search_code",
            "evidence_ref": "scanner.py:L10-L20",
        },
    ]
    # Re-running with already-recorded state produces no duplicates.
    dup_state_after: ToolAgentState = {
        "messages": dup_state["messages"],
        "tool_calls": [],
        "tool_results": dup_update["tool_results"],
        "evidence_refs": dup_update["evidence_refs"],
    }
    assert record_tool_results(dup_state_after) == {}
    passed("Test F: Duplicate prevention and provenance preservation")

    # Test G: Tools without evidence references.
    test_g_model = ScriptedToolCallingModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {
                            "path": "app/codebase_detective/scanner.py",
                            "max_chars": 500,
                        },
                        "id": "call_no_ev_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Read scanner.py successfully."),
        ]
    )

    test_g_agent = build_tool_agent(
        registry=repository_registry,
        model=test_g_model,
    )
    test_g_result = test_g_agent.invoke(
        {"messages": [HumanMessage(content="Read scanner.py.")]},
        config={"recursion_limit": 8},
    )

    assert len(test_g_result["tool_results"]) == 1
    assert test_g_result["tool_results"][0]["status"] == "success"
    assert test_g_result["evidence_refs"] == []
    passed("Test G: Tools without evidence_ref recorded as success")

    # Test H: Backward compatibility & dynamic tool registration.
    direct_model = ScriptedToolCallingModel(
        [AIMessage(content="Direct answer without tools.")]
    )
    direct_agent = build_tool_agent(
        registry=repository_registry,
        model=direct_model,
    )
    direct_result = direct_agent.invoke(
        {"messages": [HumanMessage(content="Hello!")]},
        config={"recursion_limit": 8},
    )
    assert direct_result["messages"][-1].content == "Direct answer without tools."
    assert direct_result["tool_calls"] == []
    assert direct_result["tool_results"] == []
    assert direct_result["evidence_refs"] == []

    class CustomAuditInput(BaseModel):
        topic: str = Field(min_length=1)

    def custom_audit(topic: str):
        return {
            "topic": topic,
            "items": [{"evidence_ref": f"custom/{topic}.py:L1-L10"}],
        }

    dynamic_registry = create_codebase_tool_registry(
        repository_root=PROJECT_ROOT,
        retriever=retriever,
    )
    dynamic_registry.register_tool(
        name="custom_audit",
        description="Dynamic audit tool for Session 14 test.",
        input_model=CustomAuditInput,
        function=custom_audit,
    )
    dynamic_model = ScriptedToolCallingModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "custom_audit",
                        "args": {"topic": "security"},
                        "id": "call_custom_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Custom audit complete."),
        ]
    )
    dynamic_agent = build_tool_agent(
        registry=dynamic_registry,
        model=dynamic_model,
    )
    dynamic_result = dynamic_agent.invoke(
        {"messages": [HumanMessage(content="Run custom audit.")]},
        config={"recursion_limit": 8},
    )
    assert dynamic_result["tool_calls"][0]["tool_name"] == "custom_audit"
    assert dynamic_result["tool_results"][0]["status"] == "success"
    assert dynamic_result["evidence_refs"] == [
        {
            "tool_call_id": "call_custom_1",
            "tool_name": "custom_audit",
            "evidence_ref": "custom/security.py:L1-L10",
        }
    ]
    passed("Test H: Backward compatibility and dynamic tool tracking")

    # Edge case: Malformed non-JSON output and missing tool_call_id.
    malformed_state: ToolAgentState = {
        "messages": [
            ToolMessage(
                content="not valid json {{{",
                name="broken_tool",
                tool_call_id="",
            )
        ],
        "tool_calls": [],
        "tool_results": [],
        "evidence_refs": [],
    }
    malformed_update = record_tool_results(malformed_state)
    assert len(malformed_update["tool_results"]) == 1
    assert malformed_update["tool_results"][0]["status"] == "error"
    assert (
        malformed_update["tool_results"][0]["result"]["error"]["code"]
        == "TOOL_OUTPUT_PARSE_ERROR"
    )
    assert "evidence_refs" not in malformed_update
    passed("Malformed tool output and missing tool_call_id handled safely")

    # --------------------------------------
    # 13. PERSISTENT MEMORY & CHECKPOINTING (SESSION 15)
    # --------------------------------------

    print("\n===== 13. PERSISTENT MEMORY & CHECKPOINTING (SESSION 15) =====")

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        # TEST A: SQLite checkpoint creation & missing parent directories.
        nested_db_path = tmp_dir / "nested" / "checkpoints" / "test.sqlite"
        assert not nested_db_path.parent.exists()

        test_a_model = ScriptedToolCallingModel(
            [AIMessage(content="Checkpoint initialized successfully.")]
        )
        with create_persistent_tool_agent(
            registry=repository_registry,
            model=test_a_model,
            db_path=nested_db_path,
        ) as persistent_agent:
            assert nested_db_path.exists()
            test_a_result = invoke_conversation(
                persistent_agent,
                "Hello persistent agent.",
                thread_id="thread_test_a",
            )
            assert (
                test_a_result["messages"][-1].content
                == "Checkpoint initialized successfully."
            )

        passed("Test A: SQLite checkpoint creation and nested directory setup")

        # TEST B: Same-thread conversation continuity.
        continuity_db = tmp_dir / "continuity.sqlite"

        def continuity_responder(messages):
            human_contents = [
                m.content for m in messages if isinstance(m, HumanMessage)
            ]
            ai_contents = [
                m.content for m in messages if isinstance(m, AIMessage)
            ]
            if len(human_contents) == 1:
                return AIMessage(
                    content="I found the validate_token function in auth.py."
                )
            assert "Find the authentication implementation." in human_contents
            assert any("validate_token" in c for c in ai_contents)
            return AIMessage(
                content="validate_token is called in middleware.py."
            )

        continuity_model = ContextInspectingFakeModel(continuity_responder)
        with create_persistent_tool_agent(
            registry=repository_registry,
            model=continuity_model,
            db_path=continuity_db,
        ) as agent_b:
            turn_1 = invoke_conversation(
                agent_b,
                "Find the authentication implementation.",
                thread_id="conversation_001",
            )
            assert len(turn_1["messages"]) == 2

            turn_2 = invoke_conversation(
                agent_b,
                "Where is that function called?",
                thread_id="conversation_001",
            )
            assert len(turn_2["messages"]) == 4
            assert [
                m.content
                for m in turn_2["messages"]
                if isinstance(m, HumanMessage)
            ] == [
                "Find the authentication implementation.",
                "Where is that function called?",
            ]
            assert "middleware.py" in turn_2["messages"][-1].content

        passed("Test B: Same-thread conversation continuity")

        # TEST C: Different-thread isolation.
        isolation_db = tmp_dir / "isolation.sqlite"
        iso_model = ScriptedToolCallingModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "find_function",
                            "args": {
                                "function_name": "scan_repository",
                                "path": "app/codebase_detective/scanner.py",
                            },
                            "id": "call_iso_a",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Thread A found scan_repository."),
                AIMessage(content="Thread B answered without tools."),
            ]
        )

        with create_persistent_tool_agent(
            registry=repository_registry,
            model=iso_model,
            db_path=isolation_db,
        ) as agent_c:
            res_a = invoke_conversation(
                agent_c,
                "Thread A question about scan_repository.",
                thread_id="conversation_A",
            )
            res_b = invoke_conversation(
                agent_c,
                "Thread B unrelated question.",
                thread_id="conversation_B",
            )

            assert len(res_a["tool_results"]) == 1
            assert len(res_a["evidence_refs"]) >= 1
            assert res_b["tool_results"] == []
            assert res_b["evidence_refs"] == []
            assert all(
                "Thread A" not in str(m.content) for m in res_b["messages"]
            )
            assert all(
                "Thread B" not in str(m.content) for m in res_a["messages"]
            )

        passed("Test C: Different-thread isolation")

        # TEST D & TEST E: Persistence across agent recreation & Session 14 tracking survival.
        restart_db = tmp_dir / "restart.sqlite"

        # First lifecycle: run a tool, get answer, then close context completely.
        lifecycle_1_model = ScriptedToolCallingModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "find_function",
                            "args": {
                                "function_name": "scan_repository",
                                "path": "app/codebase_detective/scanner.py",
                            },
                            "id": "call_restart_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content="I found scan_repository in app/codebase_detective/scanner.py."
                ),
            ]
        )

        with create_persistent_tool_agent(
            registry=repository_registry,
            model=lifecycle_1_model,
            db_path=restart_db,
        ) as agent_1:
            first_result = invoke_conversation(
                agent_1,
                "Find scan_repository.",
                thread_id="restart_thread_1",
            )
            assert len(first_result["tool_calls"]) == 1
            assert len(first_result["tool_results"]) == 1
            assert len(first_result["evidence_refs"]) >= 1

        # Second lifecycle: completely new model & agent instance, same SQLite file.
        def lifecycle_2_responder(messages):
            human_msgs = [
                m.content for m in messages if isinstance(m, HumanMessage)
            ]
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            ai_msgs = [m.content for m in messages if isinstance(m, AIMessage)]

            assert "Find scan_repository." in human_msgs
            assert "Where is it called?" in human_msgs
            assert len(tool_msgs) == 1
            assert any("scan_repository" in c for c in ai_msgs)
            return AIMessage(
                content="Continuing after restart: scan_repository is called in repository_tools.py."
            )

        lifecycle_2_model = ContextInspectingFakeModel(lifecycle_2_responder)
        with create_persistent_tool_agent(
            registry=repository_registry,
            model=lifecycle_2_model,
            db_path=restart_db,
        ) as agent_2:
            # Verify state before follow-up already has Session 14 tracking fields.
            restored_snapshot = agent_2.get_state(
                build_thread_config("restart_thread_1")
            )
            assert len(restored_snapshot.values["tool_calls"]) == 1
            assert len(restored_snapshot.values["tool_results"]) == 1
            assert len(restored_snapshot.values["evidence_refs"]) >= 1

            follow_up_result = invoke_conversation(
                agent_2,
                "Where is it called?",
                thread_id="restart_thread_1",
            )
            assert "Continuing after restart" in (
                follow_up_result["messages"][-1].content
            )
            assert len(follow_up_result["tool_calls"]) == 1
            assert len(follow_up_result["tool_results"]) == 1
            assert len(follow_up_result["evidence_refs"]) >= 1

        passed("Test D: Persistence across agent recreation")
        passed("Test E: Session 14 tracking survives restart")

        # TEST F: New thread starts clean on the same database.
        clean_model = ContextInspectingFakeModel(
            lambda msgs: AIMessage(content=f"Fresh thread saw {len(msgs)} msgs.")
        )
        with create_persistent_tool_agent(
            registry=repository_registry,
            model=clean_model,
            db_path=restart_db,
        ) as agent_f:
            new_thread_id = create_thread_id()
            assert new_thread_id.startswith("conv_")
            clean_result = invoke_conversation(
                agent_f,
                "Brand new conversation.",
                thread_id=new_thread_id,
            )
            assert len(clean_result["messages"]) == 2
            assert clean_result["tool_calls"] == []
            assert clean_result["tool_results"] == []
            assert clean_result["evidence_refs"] == []

        passed("Test F: New thread starts clean")

        # TEST G: Invalid thread IDs.
        for bad_id in (None, "", "   ", 123):
            expect_exception(
                ValueError,
                lambda tid=bad_id: validate_thread_id(tid),
                f"Invalid thread_id rejected: {bad_id!r}",
            )
            expect_exception(
                ValueError,
                lambda tid=bad_id: build_thread_config(tid),
                f"build_thread_config rejects: {bad_id!r}",
            )

        with create_persistent_tool_agent(
            registry=repository_registry,
            model=ScriptedToolCallingModel([]),
            db_path=restart_db,
        ) as agent_g:
            expect_exception(
                ValueError,
                lambda: invoke_conversation(agent_g, "Hi", thread_id="  "),
                "invoke_conversation rejects whitespace thread_id",
            )

        passed("Test G: Invalid thread ID validation")

        # TEST H: Backward compatibility (stateless build_tool_agent without checkpointer).
        stateless_model = FakeToolCallingModel()
        stateless_agent = build_tool_agent(
            registry=repository_registry,
            model=stateless_model,
        )
        stateless_res = stateless_agent.invoke(
            {"messages": [HumanMessage(content="Find scan_repository.")]},
            config={"recursion_limit": 8},
        )
        assert len(stateless_res["tool_calls"]) == 1
        assert len(stateless_res["tool_results"]) == 1
        assert len(stateless_res["evidence_refs"]) >= 1
        passed("Test H: Backward compatibility without checkpointer")

        # TEST I: Connection lifecycle (closed after exit, works on reopen).
        lifecycle_db = tmp_dir / "lifecycle.sqlite"
        with create_persistent_tool_agent(
            registry=repository_registry,
            model=ScriptedToolCallingModel(
                [AIMessage(content="Open lifecycle response.")]
            ),
            db_path=lifecycle_db,
        ) as agent_i:
            res_open = invoke_conversation(
                agent_i,
                "First message.",
                thread_id="lifecycle_thread",
            )
            assert res_open["messages"][-1].content == "Open lifecycle response."

        # Context has exited: underlying SQLite connection must be closed.
        expect_exception(
            sqlite3.ProgrammingError,
            lambda: agent_i.get_state(build_thread_config("lifecycle_thread")),
            "Closed checkpointer rejects operations after context exit",
        )

        # Reopen database and continue.
        with create_persistent_tool_agent(
            registry=repository_registry,
            model=ScriptedToolCallingModel(
                [AIMessage(content="Reopened lifecycle response.")]
            ),
            db_path=lifecycle_db,
        ) as agent_i_reopened:
            res_reopened = invoke_conversation(
                agent_i_reopened,
                "Second message.",
                thread_id="lifecycle_thread",
            )
            assert len(res_reopened["messages"]) == 4

        passed("Test I: Connection lifecycle cleanly opens, closes, and reopens")

        # TEST J: Checkpoint inspection via LangGraph state APIs.
        with create_persistent_tool_agent(
            registry=repository_registry,
            model=ScriptedToolCallingModel([]),
            db_path=lifecycle_db,
        ) as agent_j:
            cfg = build_thread_config("lifecycle_thread")
            latest_state = agent_j.get_state(cfg)
            history = list(agent_j.get_state_history(cfg))

            assert len(latest_state.values["messages"]) == 4
            assert len(history) >= 2
            assert latest_state.config["configurable"]["thread_id"] == (
                "lifecycle_thread"
            )

        passed("Test J: Checkpoint inspection via get_state and get_state_history")

    # --------------------------------------
    # 14. INGESTION & INDEX MANAGEMENT (SESSION 16)
    # --------------------------------------

    print("\n===== 14. INGESTION & INDEX MANAGEMENT (SESSION 16) =====")

    with tempfile.TemporaryDirectory() as idx_tmp_str:
        idx_tmp = Path(idx_tmp_str)
        sample_repo = idx_tmp / "repo"
        sample_repo.mkdir()
        (sample_repo / "app.py").write_text(
            "def greet(name: str) -> str:\n    return f'Hello, {name}'\n",
            encoding="utf-8",
        )
        (sample_repo / ".env").write_text("SECRET_KEY=do_not_index\n", encoding="utf-8")
        (sample_repo / "local.sqlite").write_text("sqlite_dummy", encoding="utf-8")

        outside_secret = idx_tmp / "outside.py"
        outside_secret.write_text("SECRET = 'outside'\n", encoding="utf-8")
        try:
            (sample_repo / "link_outside.py").symlink_to(outside_secret)
        except OSError:
            pass

        idx_store = CodeVectorStore(persist_directory=idx_tmp / "chroma")

        # 1. Initial indexing.
        r1 = index_repository(sample_repo, vector_store=idx_store, embedder=embedder)
        assert r1.files_indexed == 1
        assert r1.chunks_added >= 1
        assert r1.files_deleted == 0
        assert all(
            h != ".env" and not h.endswith(".sqlite")
            for h in idx_store.get_indexed_file_hashes()
        )
        passed("Initial repository indexing and sensitive/DB file exclusion")

        # 2. Repeated indexing (no changes -> 0 chunks added).
        r2 = index_repository(sample_repo, vector_store=idx_store, embedder=embedder)
        assert r2.files_indexed == 0
        assert r2.files_unchanged == 1
        assert r2.chunks_added == 0
        passed("Incremental indexing skips unchanged files")

        # 3. Modified source file -> stale chunks replaced.
        (sample_repo / "app.py").write_text(
            "def greet_v2(name: str) -> str:\n    return f'Hi, {name}'\n",
            encoding="utf-8",
        )
        r3 = index_repository(sample_repo, vector_store=idx_store, embedder=embedder)
        assert r3.files_indexed == 1
        assert r3.chunks_deleted >= 1
        assert r3.chunks_added >= 1
        passed("Modified file triggers stale chunk removal and re-indexing")

        # 4. Deleted source file -> stale chunks removed.
        (sample_repo / "app.py").unlink()
        r4 = index_repository(sample_repo, vector_store=idx_store, embedder=embedder)
        assert r4.files_deleted == 1
        assert r4.chunks_deleted >= 1
        assert idx_store.count() == 0
        passed("Deleted file removes stale chunks from ChromaDB")

        # 5. Empty repository & invalid repository path.
        empty_repo = idx_tmp / "empty_repo"
        empty_repo.mkdir()
        r_empty = index_repository(empty_repo, vector_store=idx_store, embedder=embedder)
        assert r_empty.total_scanned == 0
        assert r_empty.chunks_added == 0
        expect_exception(
            FileNotFoundError,
            lambda: index_repository(idx_tmp / "nonexistent", vector_store=idx_store),
            "Invalid repository path rejected",
        )
        passed("Empty and invalid repository handling")

        # 6. Large batch (> 5461 ChromaDB limit) upserts cleanly in batches.
        from app.codebase_detective.chunker import CodeChunk

        large_count = 6000
        large_chunks = [
            CodeChunk(
                chunk_id=f"batch_chunk_{i}",
                source_path=f"mod_{i % 50}.py",
                language="Python",
                content=f"def fn_{i}(): return {i}",
                start_line=1,
                end_line=1,
                chunk_type="function",
                symbol=f"fn_{i}",
            )
            for i in range(large_count)
        ]
        large_vecs = np.zeros((large_count, 4), dtype=np.float32)
        large_vecs[:, 0] = 1.0
        large_store = CodeVectorStore(persist_directory=idx_tmp / "large_chroma")
        assert large_store.add_chunks(large_chunks, large_vecs) == large_count
        assert large_store.count() == large_count
        passed("Large batch (>5461 chunks) upserts safely in ChromaDB batches")

    # --------------------------------------
    # 15. RETRIEVAL HARDENING, CITATIONS & SAFETY (SESSIONS 17-18)
    # --------------------------------------

    print("\n===== 15. RETRIEVAL HARDENING, CITATIONS & SAFETY (SESSIONS 17-18) =====")

    budget_chunks = [
        RetrievedCode(
            chunk_id=f"c{i}",
            source_path=f"mod_{i}.py",
            language="Python",
            start_line=1,
            end_line=5,
            chunk_type="function",
            symbol=f"fn_{i}",
            content="x = 1\n" * 40,
            distance=0.1 * i,
        )
        for i in range(5)
    ]
    bounded_ctx = CodeRetriever.format_context(budget_chunks, max_chars=400)
    assert len(bounded_ctx) <= 400
    assert "mod_0.py:L1-L5" in bounded_ctx
    passed("Context-size budgeting preserves top evidence")

    valid_cites, invalid_cites = validate_citations(
        ["scanner.py:L10-L20", "hallucinated.py:L99-L120"],
        [{"evidence_ref": "scanner.py:L10-L20"}],
    )
    assert valid_cites == ["scanner.py:L10-L20"]
    assert invalid_cites == ["hallucinated.py:L99-L120"]
    passed("Citation validation rejects ungrounded references")

    assert "untrusted data" in SYSTEM_PROMPT.lower()
    assert "read-only" in SYSTEM_PROMPT.lower()
    assert set(repository_registry.get_tool_names()) == {
        "search_code",
        "read_file",
        "find_function",
        "find_references",
    }
    passed("Prompt-injection defense and read-only toolset verified")

    # --------------------------------------
    # 16. CLI & OBSERVABILITY (SESSIONS 19-20)
    # --------------------------------------

    print("\n===== 16. CLI & OBSERVABILITY (SESSIONS 19-20) =====")

    assert _sanitize_value("groq_api_key", "gsk_super_secret") == "[REDACTED]"
    assert _sanitize_value("password", "my_pass") == "[REDACTED]"
    assert "...[truncated]" in _sanitize_value("source_code", "a" * 500, max_len=50)
    passed("Structured logging redacts secrets and caps large payloads")

    with tempfile.TemporaryDirectory() as cli_tmp_str:
        cli_tmp = Path(cli_tmp_str)
        cli_repo = cli_tmp / "repo"
        cli_repo.mkdir()
        (cli_repo / "auth.py").write_text(
            "def validate_token(token: str) -> bool:\n    return bool(token)\n",
            encoding="utf-8",
        )
        cli_chroma = cli_tmp / "chroma"
        cli_ckpt = cli_tmp / "ckpt.sqlite"

        assert cli_main(
            [
                "health",
                "--repo",
                str(cli_repo),
                "--checkpoint-db",
                str(cli_ckpt),
                "--db-dir",
                str(cli_chroma),
            ]
        ) == 0
        assert cli_main(
            [
                "index",
                "--repo",
                str(cli_repo),
                "--db-dir",
                str(cli_chroma),
            ]
        ) == 0
        assert cli_main(
            [
                "chat",
                "--repo",
                str(cli_repo),
                "--thread-id",
                "cli_thread_1",
                "--checkpoint-db",
                str(cli_ckpt),
                "--db-dir",
                str(cli_chroma),
                "--message",
                "Find validate_token.",
            ],
            model=ScriptedToolCallingModel(
                [AIMessage(content="validate_token is in auth.py.")]
            ),
        ) == 0
        assert cli_main(
            [
                "inspect",
                "--thread-id",
                "cli_thread_1",
                "--checkpoint-db",
                str(cli_ckpt),
            ]
        ) == 0
        assert cli_main(
            ["index", "--repo", str(cli_tmp / "missing_repo")]
        ) == 1
        passed("CLI health, index, chat, inspect, and error handling")

    # --------------------------------------
    # 17. END-TO-END SAMPLE PROJECT & EVALUATION (SESSION 21)
    # --------------------------------------

    print("\n===== 17. END-TO-END SAMPLE PROJECT & EVALUATION (SESSION 21) =====")

    with tempfile.TemporaryDirectory() as e2e_tmp_str:
        e2e_tmp = Path(e2e_tmp_str)
        proj = e2e_tmp / "sample_project"
        (proj / "auth").mkdir(parents=True)
        (proj / "database").mkdir(parents=True)
        (proj / "routes").mkdir(parents=True)

        (proj / "main.py").write_text(
            "from routes.user_routes import handle_profile_request\n\n"
            "def start_app():\n"
            "    return handle_profile_request('tok_123', 42)\n",
            encoding="utf-8",
        )
        (proj / "auth" / "__init__.py").write_text("", encoding="utf-8")
        (proj / "auth" / "validator.py").write_text(
            "def validate_token(token: str) -> bool:\n"
            "    return token.startswith('tok_')\n",
            encoding="utf-8",
        )
        (proj / "auth" / "service.py").write_text(
            "from auth.validator import validate_token\n\n"
            "def authenticate_request(token: str) -> bool:\n"
            "    return validate_token(token)\n",
            encoding="utf-8",
        )
        (proj / "database" / "connection.py").write_text(
            "def get_db_connection():\n"
            "    return {'connected': True}\n",
            encoding="utf-8",
        )
        (proj / "database" / "repository.py").write_text(
            "from database.connection import get_db_connection\n\n"
            "def fetch_user_by_id(user_id: int) -> dict:\n"
            "    conn = get_db_connection()\n"
            "    return {'id': user_id, 'db': conn['connected']}\n",
            encoding="utf-8",
        )
        (proj / "routes" / "user_routes.py").write_text(
            "from auth.service import authenticate_request\n"
            "from database.repository import fetch_user_by_id\n\n"
            "def handle_profile_request(token: str, user_id: int) -> dict:\n"
            "    if not authenticate_request(token):\n"
            "        raise PermissionError('Unauthorized')\n"
            "    return fetch_user_by_id(user_id)\n",
            encoding="utf-8",
        )

        e2e_store = CodeVectorStore(persist_directory=e2e_tmp / "chroma")
        e2e_report = index_repository(
            proj,
            vector_store=e2e_store,
            embedder=embedder,
        )
        assert e2e_report.files_indexed == 6
        assert e2e_report.chunks_added >= 6

        e2e_retriever = CodeRetriever(embedder=embedder, vector_store=e2e_store)
        e2e_registry = create_codebase_tool_registry(
            repository_root=proj,
            retriever=e2e_retriever,
        )
        e2e_ckpt = e2e_tmp / "e2e_checkpoints.sqlite"

        eval_dataset = [
            {
                "query": "Where is validate_token implemented?",
                "expected_file": "auth/validator.py",
                "tool": "find_function",
                "args": {"function_name": "validate_token"},
            },
            {
                "query": "Where is validate_token called?",
                "expected_file": "auth/service.py",
                "tool": "find_references",
                "args": {"symbol": "validate_token", "max_results": 10},
            },
            {
                "query": "How does database repository access the connection?",
                "expected_file": "database/repository.py",
                "tool": "search_code",
                "args": {"query": "database connection fetch_user_by_id", "top_k": 3},
            },
            {
                "query": "How does handle_profile_request connect auth and repository?",
                "expected_file": "routes/user_routes.py",
                "tool": "find_function",
                "args": {"function_name": "handle_profile_request"},
            },
        ]

        hits = 0
        total_tool_ok = 0

        for idx, case in enumerate(eval_dataset):
            retrieved = e2e_retriever.retrieve(case["query"], top_k=3)
            if any(r.source_path == case["expected_file"] for r in retrieved):
                hits += 1

            e2e_model = ScriptedToolCallingModel(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": case["tool"],
                                "args": case["args"],
                                "id": f"e2e_call_{idx}",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(
                        content=f"Evidence found in {case['expected_file']}."
                    ),
                ]
            )
            with create_persistent_tool_agent(
                registry=e2e_registry,
                model=e2e_model,
                db_path=e2e_ckpt,
            ) as e2e_agent:
                res = invoke_conversation(
                    e2e_agent,
                    case["query"],
                    thread_id=f"e2e_thread_{idx}",
                )
                assert res["tool_results"][0]["status"] == "success"
                total_tool_ok += 1
                assert any(
                    case["expected_file"] in e["evidence_ref"]
                    for e in res["evidence_refs"]
                )

        recall_at_3 = hits / len(eval_dataset)
        tool_success_rate = total_tool_ok / len(eval_dataset)
        print(
            f"Evaluation metrics -> Recall@3: {recall_at_3:.2f}, "
            f"Tool success rate: {tool_success_rate:.2f}"
        )
        assert recall_at_3 >= 0.75
        assert tool_success_rate == 1.0
        passed("End-to-end sample_project indexing, investigation, and evaluation")

    # --------------------------------------
    # 18. FASTAPI BACKEND API
    # --------------------------------------

    print("\n===== 18. FASTAPI BACKEND API =====")

    from fastapi.testclient import TestClient

    with tempfile.TemporaryDirectory() as api_tmp_str:
        api_tmp = Path(api_tmp_str)
        api_repo = api_tmp / "repo"
        api_repo.mkdir()
        (api_repo / "sample.py").write_text(
            "def hello_api():\n    return 'ok'\n",
            encoding="utf-8",
        )
        (api_repo / ".env").write_text("SECRET=123\n", encoding="utf-8")

        api_app = create_app(
            model=ScriptedToolCallingModel(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "find_function",
                                "args": {"function_name": "hello_api"},
                                "id": "api_call_1",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="hello_api is in sample.py."),
                    AIMessage(content="Follow-up answer on same thread."),
                ]
            ),
            db_path=api_tmp / "api_ckpt.sqlite",
            chroma_dir=api_tmp / "api_chroma",
        )

        with TestClient(api_app) as client:
            health_res = client.get("/api/health", params={"repo": str(api_repo)})
            assert health_res.status_code == 200
            assert health_res.json()["status"] == "ok"

            index_res = client.post(
                "/api/index",
                json={"repo_path": str(api_repo), "rebuild": False},
            )
            assert index_res.status_code == 200
            assert index_res.json()["files_indexed"] == 1

            chat_res = client.post(
                "/api/chat",
                json={
                    "repo_path": str(api_repo),
                    "message": "Where is hello_api?",
                },
            )
            assert chat_res.status_code == 200
            chat_data = chat_res.json()
            tid = chat_data["thread_id"]
            assert chat_data["answer"] == "hello_api is in sample.py."
            assert len(chat_data["evidence_refs"]) == 1

            threads_res = client.get("/api/threads")
            assert threads_res.status_code == 200
            assert any(
                t["thread_id"] == tid for t in threads_res.json()["threads"]
            )

            follow_res = client.post(
                "/api/chat",
                json={
                    "repo_path": str(api_repo),
                    "message": "Tell me more.",
                    "thread_id": tid,
                },
            )
            assert follow_res.status_code == 200
            assert len(follow_res.json()["messages"]) >= 4

            state_res = client.get(f"/api/threads/{tid}")
            assert state_res.status_code == 200
            assert state_res.json()["thread_id"] == tid

            file_res = client.get(
                "/api/file",
                params={"repo_path": str(api_repo), "path": "sample.py"},
            )
            assert file_res.status_code == 200
            assert "def hello_api" in file_res.json()["content"]

            bad_file_res = client.get(
                "/api/file",
                params={"repo_path": str(api_repo), "path": ".env"},
            )
            assert bad_file_res.status_code == 400

            del_res = client.delete(f"/api/threads/{tid}")
            assert del_res.status_code == 200
            assert del_res.json()["status"] == "deleted"
            threads_after = client.get("/api/threads").json()["threads"]
            assert all(t["thread_id"] != tid for t in threads_after)

        passed("FastAPI health, index, chat, threads, delete, file preview, and security")

    # --------------------------------------
    # 19. VERCEL & SERVERLESS ADAPTERS
    # --------------------------------------

    print("\n===== 19. VERCEL & SERVERLESS ADAPTERS =====")

    import io
    import zipfile
    from unittest.mock import patch
    from app.codebase_detective.embedder import CohereEmbedder
    from app.codebase_detective.repo_fetcher import (
        _safe_extract_zip,
        parse_github_url,
    )
    from api.index import app as vercel_app

    assert vercel_app is not None
    assert parse_github_url("https://github.com/octocat/Hello-World") == (
        "octocat",
        "Hello-World",
        None,
    )
    assert parse_github_url("https://github.com/octocat/Hello-World/tree/main") == (
        "octocat",
        "Hello-World",
        "main",
    )
    assert parse_github_url("/local/path/to/repo") is None

    # Test safe zip extraction & zip-slip rejection.
    with tempfile.TemporaryDirectory() as zip_tmp_str:
        zip_tmp = Path(zip_tmp_str)
        good_buf = io.BytesIO()
        with zipfile.ZipFile(good_buf, "w") as zf:
            zf.writestr("repo-abc123/src/app.py", "def ok():\n    return 1\n")
        extracted = _safe_extract_zip(good_buf.getvalue(), zip_tmp / "extracted")
        assert (extracted / "src" / "app.py").exists()

        bad_buf = io.BytesIO()
        with zipfile.ZipFile(bad_buf, "w") as zf:
            zf.writestr("../evil.py", "print('bad')")
        expect_exception(
            ValueError,
            lambda: _safe_extract_zip(bad_buf.getvalue(), zip_tmp / "bad_out"),
            "Zip-slip traversal rejected",
        )

    # Test CohereEmbedder with mocked httpx.post.
    cohere_emb = CohereEmbedder(api_key="test-cohere-key")

    class _FakeHttpResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"embeddings": {"float": [[3.0, 4.0]]}}

    with patch("app.codebase_detective.embedder.httpx.post", return_value=_FakeHttpResponse()):
        vecs = cohere_emb.embed_texts(["find auth"])
        assert vecs.shape == (1, 2)
        assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)

    passed("Vercel entrypoint, GitHub repo fetcher, zip-slip protection, and CohereEmbedder")

    # --------------------------------------
    # FINAL SUMMARY
    # --------------------------------------

    print("\n======================================")
    print("       ALL TESTS PASSED")
    print("======================================")

    print("Codebase Detective pipeline verified.")


if __name__ == "__main__":
    run_all_tests()
