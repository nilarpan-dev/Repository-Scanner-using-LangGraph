from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
from typing import Iterator

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver


DEFAULT_CHECKPOINT_DB_PATH = Path("data/checkpoints.sqlite")
CHECKPOINT_DB_ENV_VAR = "CODEBASE_DETECTIVE_CHECKPOINT_DB"


def resolve_checkpoint_db_path(
    db_path: str | Path | None = None,
) -> Path:
    """
    Resolve the SQLite checkpoint database path from an explicit
    argument, the environment variable override, or the default path.
    """

    if db_path is not None:
        raw_path = str(db_path).strip()
        if not raw_path:
            raise ValueError(
                "Checkpoint database path cannot be empty."
            )
        return Path(raw_path).expanduser()

    env_path = os.getenv(CHECKPOINT_DB_ENV_VAR, "").strip()
    if env_path:
        return Path(env_path).expanduser()

    return DEFAULT_CHECKPOINT_DB_PATH


def prepare_checkpoint_db_path(
    db_path: str | Path | None = None,
) -> Path:
    """
    Validate the checkpoint database path and ensure its parent
    directory exists.
    """

    resolved_path = resolve_checkpoint_db_path(db_path)

    if resolved_path.exists() and resolved_path.is_dir():
        raise IsADirectoryError(
            f"Checkpoint database path points to a directory: {resolved_path}"
        )

    try:
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise OSError(
            f"Failed to create checkpoint directory '{resolved_path.parent}': {error}"
        ) from error

    return resolved_path


def _apply_restrictive_permissions(db_file: Path) -> None:
    """
    Restrict checkpoint database file permissions to the owner
    where supported by the operating system.
    """

    try:
        if db_file.exists():
            os.chmod(db_file, 0o600)
    except OSError:
        pass


@contextmanager
def open_sqlite_checkpointer(
    db_path: str | Path | None = None,
) -> Iterator[SqliteSaver]:
    """
    Open a SQLite-backed LangGraph checkpointer and keep its
    connection alive for the lifetime of the context manager.
    """

    resolved_path = prepare_checkpoint_db_path(db_path)
    conn: sqlite3.Connection | None = None

    try:
        conn = sqlite3.connect(
            str(resolved_path),
            check_same_thread=False,
        )
        _apply_restrictive_permissions(resolved_path)

        # Enforce safe JSON/msgpack deserialization without pickle fallback.
        serde = JsonPlusSerializer(pickle_fallback=False)
        checkpointer = SqliteSaver(conn, serde=serde)
        checkpointer.setup()

        yield checkpointer
    except sqlite3.Error as error:
        raise RuntimeError(
            f"Failed to initialize SQLite checkpointer at '{resolved_path}': {error}"
        ) from error
    finally:
        if conn is not None:
            conn.close()
