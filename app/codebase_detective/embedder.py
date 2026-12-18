
from collections.abc import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from .chunker import CodeChunk


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class CodeEmbedder:
    """
    Converts code chunks and queries into numerical vectors.

    The model is loaded once when this class is initialized.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
    ):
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
        """
        Generate embeddings for code chunks.

        Adds file and symbol information so the embedding
        includes useful repository context.
        """

        enriched_texts = []

        for chunk in chunks:

            context = [
                f"File: {chunk.source_path}",
                f"Language: {chunk.language}",
                f"Section type: {chunk.chunk_type}",
            ]

            if chunk.symbol:
                context.append(
                    f"Symbol: {chunk.symbol}"
                )

            enriched_text = (
                "\n".join(context)
                + "\n\nSource code:\n"
                + chunk.content
            )

            enriched_texts.append(enriched_text)

        return self.embed_texts(enriched_texts)
