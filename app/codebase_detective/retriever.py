
from dataclasses import dataclass

from .embedder import CodeEmbedder
from .observability import log_event
from .vector_store import CodeVectorStore


@dataclass(frozen=True)
class RetrievedCode:
    """Represents a retrieved code section with its evidence."""

    chunk_id: str
    source_path: str
    language: str
    start_line: int
    end_line: int
    chunk_type: str
    symbol: str | None
    content: str
    distance: float

    @property
    def evidence_ref(self) -> str:
        """Generate a reference to the original source code."""

        return (
            f"{self.source_path}:"
            f"L{self.start_line}-L{self.end_line}"
        )


class CodeRetriever:
    """
    Retrieves relevant source-code chunks using semantic search.

    Responsibilities:
    1. Validate the user's question.
    2. Connect to the persistent vector database.
    3. Generate a query embedding.
    4. Search for relevant code chunks.
    5. Return structured retrieval results.
    6. Preserve source-code references.
    """

    def __init__(
        self,
        embedder: CodeEmbedder | None = None,
        vector_store: CodeVectorStore | None = None,
    ):
        """
        Initialize the retriever.

        Expensive resources such as the embedding model
        are initialized only when they are actually needed.
        """

        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
    ) -> list[RetrievedCode]:
        """
        Retrieve relevant code chunks for a natural-language question.
        """

        # STEP 1: Validate the question.

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                "Question must be a non-empty string."
            )

        # STEP 2: Validate top_k.

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer."
            )

        # STEP 3: Initialize the vector store if required.

        if self.vector_store is None:
            self.vector_store = CodeVectorStore()

        # STEP 4: Check whether the database contains data.

        # Don't load the embedding model if there are no
        # indexed code chunks to search.

        if self.vector_store.count() == 0:
            return []

        # STEP 5: Initialize the embedding model only when needed.

        if self.embedder is None:
            self.embedder = CodeEmbedder()

        # STEP 6: Convert the user's question into an embedding.

        query_embedding = self.embedder.embed_texts(
            [question.strip()]
        )[0]

        # STEP 7: Search ChromaDB for relevant code chunks.

        matches = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        # STEP 8: Convert database results into structured objects,
        # deduplicating identical evidence references.

        log_event("retrieval_started", top_k=top_k)

        retrieved_results = []
        seen_evidence_refs: set[str] = set()

        for match in matches:

            metadata = match["metadata"]

            result = RetrievedCode(
                chunk_id=match["chunk_id"],
                source_path=metadata["source_path"],
                language=metadata["language"],
                start_line=metadata["start_line"],
                end_line=metadata["end_line"],
                chunk_type=metadata["chunk_type"],
                symbol=metadata.get("symbol") or None,
                content=match["content"],
                distance=match["distance"],
            )

            if result.evidence_ref in seen_evidence_refs:
                continue
            seen_evidence_refs.add(result.evidence_ref)

            retrieved_results.append(result)

        log_event(
            "retrieval_completed",
            results_count=len(retrieved_results),
        )

        return retrieved_results

    @staticmethod
    def format_context(
        results: list[RetrievedCode],
        max_chars: int = 16000,
    ) -> str:
        """
        Format retrieved code chunks into context for an LLM,
        respecting a maximum character budget while keeping complete
        highest-ranked chunks.
        """

        if not results:
            return ""

        sections = []
        total_chars = 0
        separator = "\n\n---\n\n"

        for index, result in enumerate(results, start=1):

            section = (
                f"Evidence {index}\n"
                f"Source: {result.evidence_ref}\n"
                f"Language: {result.language}\n"
                f"Symbol: {result.symbol or 'Module-level code'}\n"
                f"Code:\n"
                f"{result.content}"
            )

            added_chars = len(section) + (len(separator) if sections else 0)
            if sections and total_chars + added_chars > max_chars:
                break

            sections.append(section)
            total_chars += added_chars

        return separator.join(sections)