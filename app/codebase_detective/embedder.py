from collections.abc import Sequence
import os

import httpx
import numpy as np

from .chunker import CodeChunk


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COHERE_MODEL = "embed-english-v3.0"
COHERE_EMBED_URL = "https://api.cohere.com/v2/embed"


def _format_chunks_for_embedding(chunks: Sequence[CodeChunk]) -> list[str]:
    """Format code chunks with file, language, and symbol metadata."""

    enriched_texts: list[str] = []
    for chunk in chunks:
        context = [
            f"File: {chunk.source_path}",
            f"Language: {chunk.language}",
            f"Section type: {chunk.chunk_type}",
        ]
        if chunk.symbol:
            context.append(f"Symbol: {chunk.symbol}")

        enriched_texts.append(
            "\n".join(context) + "\n\nSource code:\n" + chunk.content
        )
    return enriched_texts


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows of a 2D embedding matrix to unit L2 norm."""

    if vectors.size == 0:
        return vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class CodeEmbedder:
    """
    Converts code chunks and queries into numerical vectors locally.

    The model is loaded once when this class is initialized.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name

        self.model = SentenceTransformer(
            model_name,
            device="cpu",
        )

        self.embedding_dimension = (
            self.model.get_embedding_dimension()
        )

    def embed_texts(
        self,
        texts: Sequence[str],
    ) -> np.ndarray:
        """Convert a sequence of texts into embeddings."""

        if not texts:
            return np.empty(
                (0, self.embedding_dimension),
                dtype=np.float32,
            )

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "All input texts must be non-empty strings."
            )

        embeddings = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return np.asarray(
            embeddings,
            dtype=np.float32,
        )

    def embed_chunks(
        self,
        chunks: Sequence[CodeChunk],
    ) -> np.ndarray:
        """Generate embeddings for code chunks."""

        return self.embed_texts(_format_chunks_for_embedding(chunks))


class CohereEmbedder:
    """
    Cloud-based embedder using Cohere's /v2/embed REST API via httpx.
    Keeps serverless deployments (e.g. Vercel) under bundle-size limits.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = DEFAULT_COHERE_MODEL,
        timeout: float = 30.0,
    ):
        resolved_key = (api_key or os.getenv("COHERE_API_KEY", "")).strip()
        if not resolved_key:
            raise RuntimeError("COHERE_API_KEY is missing.")

        self.api_key = resolved_key
        self.model_name = model_name
        self.timeout = timeout
        self.embedding_dimension = 1024

    def _embed_batch(
        self,
        texts: Sequence[str],
        *,
        input_type: str,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, self.embedding_dimension), dtype=np.float32)

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("All input texts must be non-empty strings.")

        all_rows: list[list[float]] = []
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        for start in range(0, len(texts), 96):
            batch = list(texts[start:start + 96])
            response = httpx.post(
                COHERE_EMBED_URL,
                headers=headers,
                json={
                    "model": self.model_name,
                    "texts": batch,
                    "input_type": input_type,
                    "embedding_types": ["float"],
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            rows = data.get("embeddings", {}).get("float") or []
            all_rows.extend(rows)

        matrix = np.asarray(all_rows, dtype=np.float32)
        if matrix.ndim == 2 and matrix.shape[1] > 0:
            self.embedding_dimension = int(matrix.shape[1])
        return _l2_normalize(matrix)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed search queries."""

        return self._embed_batch(texts, input_type="search_query")

    def embed_chunks(self, chunks: Sequence[CodeChunk]) -> np.ndarray:
        """Embed code chunks for document indexing."""

        return self._embed_batch(
            _format_chunks_for_embedding(chunks),
            input_type="search_document",
        )


def create_embedder() -> CodeEmbedder | CohereEmbedder:
    """
    Create the configured embedder. Uses Cohere when
    CODEBASE_DETECTIVE_EMBEDDER=cohere or when running on Vercel with
    COHERE_API_KEY configured; otherwise uses local CodeEmbedder.
    """

    mode = os.getenv("CODEBASE_DETECTIVE_EMBEDDER", "auto").strip().lower()
    if mode == "cohere":
        return CohereEmbedder()
    if mode == "local":
        return CodeEmbedder()

    if os.getenv("VERCEL") or os.getenv("COHERE_API_KEY", "").strip():
        return CohereEmbedder()

    return CodeEmbedder()
