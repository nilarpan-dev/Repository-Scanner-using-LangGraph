
import json
import os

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

from app.codebase_detective.tool_agent import build_tool_agent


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

    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is missing from .env"
        )

    answerer = CodeAnswerer()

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
    passed("Groq generation through LangGraph")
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
                "max_chars": 3000,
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
    # FINAL SUMMARY
    # --------------------------------------

    print("\n======================================")
    print("       ALL TESTS PASSED")
    print("======================================")

    print("Codebase Detective pipeline verified.")


if __name__ == "__main__":
    run_all_tests()
