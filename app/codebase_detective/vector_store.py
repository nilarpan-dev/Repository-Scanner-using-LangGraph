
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
        extra_metadata: Sequence[dict[str, str | int]] | None = None,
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
        metadatas = []
        for index, chunk in enumerate(chunks):
            metadata = {
                "source_path": chunk.source_path,
                "language": chunk.language,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "chunk_type": chunk.chunk_type,
                "symbol": chunk.symbol or "",
            }
            if extra_metadata is not None and index < len(extra_metadata):
                metadata.update(extra_metadata[index])
            metadatas.append(metadata)

        # Upsert inserts new records and updates existing IDs in safe batches
        # so large repositories do not exceed ChromaDB's max batch size.
        embedding_rows = embeddings.tolist()
        max_batch = 2000
        get_max_batch = getattr(self.client, "get_max_batch_size", None)
        if callable(get_max_batch):
            try:
                max_batch = min(max_batch, int(get_max_batch()))
            except (TypeError, ValueError):
                pass
        max_batch = max(1, max_batch)

        for start in range(0, len(ids), max_batch):
            end = start + max_batch
            self.collection.upsert(
                ids=ids[start:end],
                embeddings=embedding_rows[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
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

    def get_indexed_file_hashes(
        self,
        repo_root: str | None = None,
    ) -> dict[str, str]:
        """
        Return a mapping of `source_path -> file_hash` for currently
        indexed chunks.
        """

        if self.collection.count() == 0:
            return {}

        where = {"repo_root": repo_root} if repo_root else None
        records = self.collection.get(
            where=where,
            include=["metadatas"],
        )

        hashes: dict[str, str] = {}
        for metadata in records.get("metadatas") or []:
            if not metadata:
                continue
            source_path = metadata.get("source_path")
            file_hash = metadata.get("file_hash", "")
            if source_path and source_path not in hashes:
                hashes[str(source_path)] = str(file_hash)

        return hashes

    def delete_by_source_paths(
        self,
        source_paths: Sequence[str],
    ) -> int:
        """Delete all stored chunks belonging to the given source paths."""

        unique_paths = [p for p in dict.fromkeys(source_paths) if p]
        if not unique_paths or self.collection.count() == 0:
            return 0

        deleted_count = 0
        for start in range(0, len(unique_paths), 500):
            batch_paths = unique_paths[start:start + 500]
            existing = self.collection.get(
                where={"source_path": {"$in": batch_paths}},
                include=[],
            )
            ids_to_delete = existing.get("ids") or []
            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                deleted_count += len(ids_to_delete)

        return deleted_count

    def clear(self) -> None:
        """Remove all chunks from the collection for a clean rebuild."""

        self.client.delete_collection(name=COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
