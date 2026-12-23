import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .chunker import CodeChunk


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "chroma"

COLLECTION_NAME = "codebase_chunks"


def _validate_chunks_and_embeddings(
    chunks: Sequence[CodeChunk],
    embeddings: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Validate chunks and normalized 2D embeddings before storage."""

    array = np.asarray(embeddings, dtype=np.float32)

    if array.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional array.")

    if len(chunks) != array.shape[0]:
        raise ValueError("Number of chunks must match number of embeddings.")

    if not np.isfinite(array).all():
        raise ValueError("Embeddings contain invalid numerical values.")

    if not np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=1e-5):
        raise ValueError("Expected normalized embeddings.")

    if not all(chunk.content.strip() for chunk in chunks):
        raise ValueError("Empty chunks cannot be stored.")

    ids = [chunk.chunk_id for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs found.")

    return array, ids


def _validate_query_vector(query_embedding: np.ndarray) -> np.ndarray:
    """Validate a 1D query vector."""

    vector = np.asarray(query_embedding, dtype=np.float32)
    if vector.ndim != 1:
        raise ValueError("Query embedding must be one-dimensional.")
    if not np.isfinite(vector).all():
        raise ValueError("Query embedding contains invalid values.")
    return vector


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
        import chromadb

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

        validated_embeddings, ids = _validate_chunks_and_embeddings(
            chunks, embeddings
        )

        documents = [chunk.content for chunk in chunks]
        metadatas = []
        for index, chunk in enumerate(chunks):
            metadata: dict[str, Any] = {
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

        # Upsert in safe batches so large repositories do not exceed
        # ChromaDB's max batch size.
        embedding_rows = validated_embeddings.tolist()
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
            raise ValueError("top_k must be greater than zero.")

        vector = _validate_query_vector(query_embedding)

        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[vector.tolist()],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        matches = []
        for index, chunk_id in enumerate(results["ids"][0]):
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
        """Return a mapping of `source_path -> file_hash`."""

        if self.collection.count() == 0:
            return {}

        where = {"repo_root": repo_root} if repo_root else None
        records = self.collection.get(where=where, include=["metadatas"])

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


class PgVectorStore:
    """
    PostgreSQL + pgvector store for serverless deployments (Neon / Supabase).
    Implements the same interface as CodeVectorStore.
    """

    def __init__(
        self,
        database_url: str | None = None,
        dimension: int = 1024,
    ):
        import psycopg

        conn_str = (database_url or os.getenv("DATABASE_URL", "")).strip()
        if not conn_str:
            raise RuntimeError("DATABASE_URL is missing.")

        self._psycopg = psycopg
        self.database_url = conn_str
        self.dimension = dimension
        self.persist_directory = "postgresql+pgvector"
        self._ensure_schema()

    def _connect(self):
        return self._psycopg.connect(self.database_url)

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {COLLECTION_NAME} (
                    chunk_id TEXT PRIMARY KEY,
                    repo_root TEXT NOT NULL DEFAULT '',
                    source_path TEXT NOT NULL,
                    language TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    chunk_type TEXT NOT NULL,
                    symbol TEXT NOT NULL DEFAULT '',
                    file_hash TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    embedding vector({self.dimension}) NOT NULL
                );
                """
            )
            conn.commit()

    @staticmethod
    def _to_vector_literal(vec: Sequence[float]) -> str:
        return "[" + ",".join(f"{float(x):.8f}" for x in vec) + "]"

    def add_chunks(
        self,
        chunks: Sequence[CodeChunk],
        embeddings: np.ndarray,
        extra_metadata: Sequence[dict[str, str | int]] | None = None,
    ) -> int:
        if not chunks:
            return 0

        validated_embeddings, _ = _validate_chunks_and_embeddings(
            chunks, embeddings
        )
        rows = validated_embeddings.tolist()

        with self._connect() as conn:
            with conn.cursor() as cur:
                for index, chunk in enumerate(chunks):
                    extra = (
                        extra_metadata[index]
                        if extra_metadata is not None and index < len(extra_metadata)
                        else {}
                    )
                    cur.execute(
                        f"""
                        INSERT INTO {COLLECTION_NAME} (
                            chunk_id, repo_root, source_path, language,
                            start_line, end_line, chunk_type, symbol,
                            file_hash, content, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (chunk_id) DO UPDATE SET
                            repo_root = EXCLUDED.repo_root,
                            source_path = EXCLUDED.source_path,
                            language = EXCLUDED.language,
                            start_line = EXCLUDED.start_line,
                            end_line = EXCLUDED.end_line,
                            chunk_type = EXCLUDED.chunk_type,
                            symbol = EXCLUDED.symbol,
                            file_hash = EXCLUDED.file_hash,
                            content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding;
                        """,
                        (
                            chunk.chunk_id,
                            str(extra.get("repo_root", "")),
                            chunk.source_path,
                            chunk.language,
                            chunk.start_line,
                            chunk.end_line,
                            chunk.chunk_type,
                            chunk.symbol or "",
                            str(extra.get("file_hash", "")),
                            chunk.content,
                            self._to_vector_literal(rows[index]),
                        ),
                    )
            conn.commit()
        return len(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        vector = _validate_query_vector(query_embedding)
        vec_literal = self._to_vector_literal(vector.tolist())

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT chunk_id, content, source_path, language,
                       start_line, end_line, chunk_type, symbol,
                       (embedding <=> %s::vector) AS distance
                FROM {COLLECTION_NAME}
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (vec_literal, vec_literal, top_k),
            ).fetchall()

        return [
            {
                "chunk_id": row[0],
                "content": row[1],
                "metadata": {
                    "source_path": row[2],
                    "language": row[3],
                    "start_line": row[4],
                    "end_line": row[5],
                    "chunk_type": row[6],
                    "symbol": row[7],
                },
                "distance": float(row[8]),
            }
            for row in rows
        ]

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute(f"SELECT COUNT(*) FROM {COLLECTION_NAME};").fetchone()
        return int(row[0]) if row else 0

    def get_indexed_file_hashes(
        self,
        repo_root: str | None = None,
    ) -> dict[str, str]:
        with self._connect() as conn:
            if repo_root:
                rows = conn.execute(
                    f"SELECT DISTINCT source_path, file_hash FROM {COLLECTION_NAME} WHERE repo_root = %s;",
                    (repo_root,),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT DISTINCT source_path, file_hash FROM {COLLECTION_NAME};"
                ).fetchall()
        return {str(r[0]): str(r[1]) for r in rows if r[0]}

    def delete_by_source_paths(self, source_paths: Sequence[str]) -> int:
        unique_paths = [p for p in dict.fromkeys(source_paths) if p]
        if not unique_paths:
            return 0
        with self._connect() as conn:
            cur = conn.execute(
                f"DELETE FROM {COLLECTION_NAME} WHERE source_path = ANY(%s);",
                (unique_paths,),
            )
            conn.commit()
            return int(cur.rowcount or 0)

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute(f"TRUNCATE TABLE {COLLECTION_NAME};")
            conn.commit()


def create_vector_store(
    persist_directory: str | Path | None = None,
    database_url: str | None = None,
) -> CodeVectorStore | PgVectorStore:
    """
    Create the configured vector store. Uses PgVectorStore when DATABASE_URL
    is set (and no explicit local Chroma persist_directory is requested);
    otherwise uses local ChromaDB CodeVectorStore.
    """

    resolved_pg = (database_url or os.getenv("DATABASE_URL", "")).strip()
    if resolved_pg and persist_directory is None:
        return PgVectorStore(database_url=resolved_pg)

    return CodeVectorStore(persist_directory=persist_directory or DEFAULT_DB_PATH)
