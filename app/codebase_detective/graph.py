
import math
from dataclasses import asdict
from typing import Any, Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from .retriever import CodeRetriever, RetrievedCode
from .answerer import CodeAnswerer
from .query_rewriter import CodeQueryRewriter


DEFAULT_RELEVANCE_DISTANCE = 0.55
DEFAULT_MAX_RETRIES = 2
MAX_ALLOWED_RETRIES = 3


class DetectiveState(TypedDict):
    """Shared state for the Codebase Detective workflow."""

    # Original question.
    question: str

    # Current search configuration.
    current_query: NotRequired[str]
    query_history: NotRequired[list[str]]
    top_k: NotRequired[int]

    # Retry configuration.
    retry_count: NotRequired[int]
    max_retries: NotRequired[int]

    # Relevance configuration.
    relevance_threshold: NotRequired[float]

    # Retrieval results.
    retrieved_code: NotRequired[list[dict[str, Any]]]
    relevant_code: NotRequired[list[dict[str, Any]]]

    # Relevance evaluation.
    is_relevant: NotRequired[bool]
    best_distance: NotRequired[float | None]

    # Query rewriting.
    rewrite_failed: NotRequired[bool]
    last_rewrite_error: NotRequired[str]

    # Final response.
    answer: NotRequired[str]
    evidence_refs: NotRequired[list[str]]
    insufficient_evidence: NotRequired[bool]


def route_after_relevance(
    state: DetectiveState,
) -> Literal["relevant", "retry", "insufficient_evidence"]:
    """
    Decide whether to generate an answer, retry or stop.
    """

    if state.get("is_relevant", False):
        return "relevant"

    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", DEFAULT_MAX_RETRIES)

    if retry_count < max_retries:
        return "retry"

    return "insufficient_evidence"


def route_after_rewrite(
    state: DetectiveState,
) -> Literal["retrieve_code", "insufficient_evidence"]:
    """
    Decide whether to continue retrieval after rewriting.
    """

    if state.get("rewrite_failed", False):
        return "insufficient_evidence"

    return "retrieve_code"


def build_codebase_graph(
    retriever: CodeRetriever | None = None,
    answerer: CodeAnswerer | None = None,
    query_rewriter: CodeQueryRewriter | None = None,
):
    """
    Build the retry-enabled Codebase Detective graph.
    """

    # Initialize or reuse application components.
    code_retriever = retriever or CodeRetriever()
    code_answerer = answerer or CodeAnswerer()
    code_query_rewriter = query_rewriter or CodeQueryRewriter()

    # NODE 1: Retrieve repository code.
    def retrieve_code_node(
        state: DetectiveState,
    ) -> dict:

        max_retries = state.get(
            "max_retries",
            DEFAULT_MAX_RETRIES,
        )

        retry_count = state.get(
            "retry_count",
            0,
        )

        # Validate retry configuration.
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or not 0 <= max_retries <= MAX_ALLOWED_RETRIES
        ):
            raise ValueError(
                f"max_retries must be between 0 and {MAX_ALLOWED_RETRIES}."
            )

        if (
            isinstance(retry_count, bool)
            or not isinstance(retry_count, int)
            or not 0 <= retry_count <= max_retries
        ):
            raise ValueError(
                "retry_count must be between zero and max_retries."
            )

        # The first search uses the original question.
        # Subsequent searches use rewritten queries.
        current_query = state.get(
            "current_query",
            state["question"],
        )

        # Maintain query history.
        query_history = list(
            state.get("query_history", [])
        )

        # Record the current query only once.
        if (
            not query_history
            or query_history[-1] != current_query
        ):
            query_history.append(current_query)

        # Retrieve code using the current query.
        retrieved_results = code_retriever.retrieve(
            question=current_query,
            top_k=state.get("top_k", 5),
        )

        serialized_results = [
            asdict(result)
            for result in retrieved_results
        ]

        return {
            "current_query": current_query,
            "query_history": query_history,
            "retry_count": retry_count,
            "max_retries": max_retries,
            "retrieved_code": serialized_results,
        }

    # NODE 2: Check retrieved-code relevance.
    def check_relevance_node(
        state: DetectiveState,
    ) -> dict:

        raw_results = state.get(
            "retrieved_code",
            [],
        )

        threshold = state.get(
            "relevance_threshold",
            DEFAULT_RELEVANCE_DISTANCE,
        )

        # Validate the distance threshold.
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0 <= threshold <= 2
        ):
            raise ValueError(
                "Relevance threshold must be between 0 and 2."
            )

        retrieved_results = [
            RetrievedCode(**item)
            for item in raw_results
        ]

        finite_distances = [
            item.distance
            for item in retrieved_results
            if math.isfinite(item.distance)
        ]

        best_distance = (
            min(finite_distances)
            if finite_distances
            else None
        )

        # Retain only chunks passing the threshold.
        relevant_results = [
            item
            for item in retrieved_results
            if (
                math.isfinite(item.distance)
                and item.distance <= threshold
            )
        ]

        return {
            "relevant_code": [
                asdict(item)
                for item in relevant_results
            ],
            "is_relevant": bool(relevant_results),
            "best_distance": best_distance,
            "relevance_threshold": float(threshold),
        }

    # NODE 3: Rewrite the search query.
    def rewrite_query_node(
        state: DetectiveState,
    ) -> dict:

        current_query = state.get(
            "current_query",
            state["question"],
        )

        previous_queries = state.get(
            "query_history",
            [],
        )

        raw_results = state.get(
            "retrieved_code",
            [],
        )

        retrieved_results = [
            RetrievedCode(**item)
            for item in raw_results
        ]

        rewritten_query = code_query_rewriter.rewrite(
            original_question=state["question"],
            current_query=current_query,
            previous_queries=previous_queries,
            retrieved_code=retrieved_results,
        )

        # Validate the rewrite before executing another retrieval.
        if (
            not isinstance(rewritten_query, str)
            or not rewritten_query.strip()
        ):
            return {
                "rewrite_failed": True,
                "last_rewrite_error": (
                    "The query rewriter returned an empty query."
                ),
            }

        normalized_query = rewritten_query.strip().casefold()

        previous_normalized_queries = {
            query.strip().casefold()
            for query in previous_queries
        }

        # Prevent repeated searches with the same query.
        if normalized_query in previous_normalized_queries:
            return {
                "rewrite_failed": True,
                "last_rewrite_error": (
                    "The query rewriter repeated a previously "
                    "attempted search query."
                ),
            }

        return {
            "current_query": rewritten_query.strip(),
            "retry_count": state.get("retry_count", 0) + 1,
            "rewrite_failed": False,
            "last_rewrite_error": "",
        }

    # NODE 4: Generate an answer using Groq.
    def generate_answer_node(
        state: DetectiveState,
    ) -> dict:

        retrieved_code = [
            RetrievedCode(**item)
            for item in state.get("relevant_code", [])
        ]

        answer_result = code_answerer.answer(
            question=state["question"],
            retrieved_code=retrieved_code,
        )

        return {
            "answer": answer_result.answer,
            "evidence_refs": answer_result.evidence_refs,
            "insufficient_evidence": (
                answer_result.insufficient_evidence
            ),
        }

    # NODE 5: Handle insufficient evidence.
    def insufficient_evidence_node(
        state: DetectiveState,
    ) -> dict:

        if state.get("rewrite_failed", False):

            message = (
                "I couldn't produce a new search query. "
                "The investigation has stopped to avoid "
                "repeating the same search."
            )

        elif not state.get("retrieved_code", []):

            message = (
                "I couldn't find any code chunks in the "
                "indexed repository for this question, "
                "even after retrying the search."
            )

        else:

            message = (
                "I couldn't find sufficiently relevant code "
                "after the allowed search attempts. "
                "I cannot provide a reliable answer from "
                "the available evidence."
            )

        return {
            "answer": message,
            "evidence_refs": [],
            "insufficient_evidence": True,
        }

    # Build the graph.
    workflow = StateGraph(DetectiveState)

    # Register nodes.
    workflow.add_node(
        "retrieve_code",
        retrieve_code_node,
    )

    workflow.add_node(
        "check_relevance",
        check_relevance_node,
    )

    workflow.add_node(
        "rewrite_query",
        rewrite_query_node,
    )

    workflow.add_node(
        "generate_answer",
        generate_answer_node,
    )

    workflow.add_node(
        "insufficient_evidence",
        insufficient_evidence_node,
    )

    # Define the initial path.
    workflow.add_edge(
        START,
        "retrieve_code",
    )

    workflow.add_edge(
        "retrieve_code",
        "check_relevance",
    )

    # Route based on retrieval relevance and retry count.
    workflow.add_conditional_edges(
        "check_relevance",
        route_after_relevance,
        {
            "relevant": "generate_answer",
            "retry": "rewrite_query",
            "insufficient_evidence": "insufficient_evidence",
        },
    )

    # Route after attempting to rewrite the query.
    workflow.add_conditional_edges(
        "rewrite_query",
        route_after_rewrite,
        {
            "retrieve_code": "retrieve_code",
            "insufficient_evidence": "insufficient_evidence",
        },
    )

    # Terminal nodes.
    workflow.add_edge(
        "generate_answer",
        END,
    )

    workflow.add_edge(
        "insufficient_evidence",
        END,
    )

    return workflow.compile()
 