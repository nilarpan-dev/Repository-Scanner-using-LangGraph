
from pathlib import Path
from typing import Sequence

import chromadb
import numpy as np

from .chunker import CodeChunk


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "chroma"

COLLECTION_NAME = "codebase_chunks"


class CodeVectorStore:
    """
    Stores and searches source-code chunks using ChromaDB.

    Embeddings are generated externally by CodeEmbedder.
    ChromaDB is responsible for storage and retrieval.
    """

    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_DB_PATH,
    ):
        self.persist_directory = Path(
            persist_directory
        ).expanduser().resolve()

        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: Sequence[CodeChunk],
        embeddings: np.ndarray,
    ) -> int:
        """Store code chunks with their vectors and metadata."""

        if not chunks:
            return 0

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a two-dimensional array."
            )

        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                "Number of chunks must match number of embeddings."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embeddings contain invalid numerical values."
            )

        if not np.allclose(
            np.linalg.norm(embeddings, axis=1),
            1.0,
            atol=1e-5,
        ):
            raise ValueError(
                "Expected normalized embeddings."
            )

        if not all(chunk.content.strip() for chunk in chunks):
            raise ValueError(
                "Empty chunks cannot be stored."
            )

        ids = [
            chunk.chunk_id
            for chunk in chunks
        ]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate chunk IDs found."
            )

        # Store the original source code as documents.
        documents = [
            chunk.content
            for chunk in chunks
        ]

        # Store searchable metadata separately.
        metadatas = [
            {
                "source_path": chunk.source_path,
                "language": chunk.language,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "chunk_type": chunk.chunk_type,
                "symbol": chunk.symbol or "",
            }
            for chunk in chunks
        ]

        # Upsert inserts new records and updates existing IDs.
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas,
        )

        return len(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict]:
        """Find the most relevant code chunks."""

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        vector = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if vector.ndim != 1:
            raise ValueError(
                "Query embedding must be one-dimensional."
            )

        if not np.isfinite(vector).all():
            raise ValueError(
                "Query embedding contains invalid values."
            )

        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[vector.tolist()],
            n_results=min(
                top_k,
                self.collection.count(),
            ),
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        matches = []

        for index, chunk_id in enumerate(
            results["ids"][0]
        ):
            matches.append(
                {
                    "chunk_id": chunk_id,
                    "content": results["documents"][0][index],
                    "metadata": results["metadatas"][0][index],
                    "distance": results["distances"][0][index],
                }
            )

        return matches

    def count(self) -> int:
        """Return the number of stored chunks."""

        return self.collection.count()
