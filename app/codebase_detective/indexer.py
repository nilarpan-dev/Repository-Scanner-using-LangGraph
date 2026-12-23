from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import time
from typing import Callable

from .chunker import CodeChunk, chunk_code_file
from .embedder import CodeEmbedder, CohereEmbedder, create_embedder
from .file_reader import read_source_file
from .observability import log_event
from .scanner import scan_repository
from .vector_store import CodeVectorStore, PgVectorStore, create_vector_store


@dataclass
class IndexingReport:
    """Summary of a repository ingestion/indexing run."""

    repo_root: str
    total_scanned: int = 0
    files_indexed: int = 0
    files_unchanged: int = 0
    files_deleted: int = 0
    files_skipped: int = 0
    chunks_added: int = 0
    chunks_deleted: int = 0
    total_stored_chunks: int = 0
    duration_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)


def _compute_content_hash(content: str) -> str:
    """Compute a deterministic SHA-256 hash of file contents."""

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def index_repository(
    repository_path: str | Path,
    *,
    vector_store: CodeVectorStore | PgVectorStore | None = None,
    embedder: CodeEmbedder | CohereEmbedder | None = None,
    rebuild: bool = False,
    progress_callback: Callable[[str, str], None] | None = None,
) -> IndexingReport:
    """
    Scan, read, chunk, embed, and store a repository in ChromaDB.

    Supports incremental indexing:
    - Unchanged files (matching SHA-256 content hash) are skipped without
      re-computing embeddings.
    - Modified files have their stale chunks removed and new chunks upserted.
    - Deleted files have their stale chunks removed from the vector store.
    """

    started_at = time.monotonic()
    summary = scan_repository(repository_path)
    repo_root = summary.root

    log_event(
        "repository_indexing_started",
        repo_root=repo_root,
        scanned_files=summary.total_files,
        rebuild=rebuild,
    )
    if progress_callback:
        progress_callback("scan", f"Scanned {summary.total_files} files")

    store = vector_store or create_vector_store()

    if rebuild:
        store.clear()
        existing_hashes: dict[str, str] = {}
    else:
        existing_hashes = store.get_indexed_file_hashes()

    report = IndexingReport(
        repo_root=repo_root,
        total_scanned=summary.total_files,
    )

    scanned_paths = {item.path for item in summary.files}
    deleted_paths = [
        path for path in existing_hashes if path not in scanned_paths
    ]
    if deleted_paths:
        report.chunks_deleted += store.delete_by_source_paths(deleted_paths)
        report.files_deleted = len(deleted_paths)

    pending_chunks: list[CodeChunk] = []
    pending_metadata: list[dict[str, str | int]] = []
    modified_paths: list[str] = []

    for file_meta in summary.files:
        try:
            code_file = read_source_file(repo_root, file_meta.path)
        except (OSError, ValueError, UnicodeError) as error:
            report.files_skipped += 1
            report.errors.append(f"{file_meta.path}: {error}")
            continue

        file_hash = _compute_content_hash(code_file.content)

        if not rebuild and existing_hashes.get(file_meta.path) == file_hash:
            report.files_unchanged += 1
            continue

        if file_meta.path in existing_hashes:
            modified_paths.append(file_meta.path)

        chunks = chunk_code_file(code_file)
        if not chunks:
            report.files_skipped += 1
            continue

        report.files_indexed += 1
        for chunk in chunks:
            pending_chunks.append(chunk)
            pending_metadata.append(
                {
                    "repo_root": repo_root,
                    "file_hash": file_hash,
                }
            )

    if modified_paths:
        report.chunks_deleted += store.delete_by_source_paths(modified_paths)

    if pending_chunks:
        code_embedder = embedder or create_embedder()
        batch_size = 256
        total_pending = len(pending_chunks)
        for start in range(0, total_pending, batch_size):
            end = min(start + batch_size, total_pending)
            if progress_callback:
                progress_callback(
                    "embed",
                    f"Embedding chunks {start + 1}-{end} of {total_pending}",
                )
            batch_chunks = pending_chunks[start:end]
            batch_meta = pending_metadata[start:end]
            embeddings = code_embedder.embed_chunks(batch_chunks)
            report.chunks_added += store.add_chunks(
                batch_chunks,
                embeddings,
                extra_metadata=batch_meta,
            )

    report.total_stored_chunks = store.count()
    report.duration_seconds = round(time.monotonic() - started_at, 4)

    log_event(
        "repository_indexing_completed",
        repo_root=repo_root,
        files_indexed=report.files_indexed,
        files_unchanged=report.files_unchanged,
        files_deleted=report.files_deleted,
        chunks_added=report.chunks_added,
        chunks_deleted=report.chunks_deleted,
        duration_seconds=report.duration_seconds,
    )
    if progress_callback:
        progress_callback(
            "complete",
            f"Indexed {report.files_indexed} files ({report.chunks_added} chunks)",
        )

    return report
