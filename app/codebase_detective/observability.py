import json
import logging
import os
from typing import Any


LOGGER_NAME = "codebase_detective"

_SENSITIVE_KEY_FRAGMENTS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "token",
    "credential",
    "authorization",
)


def _sanitize_value(key: str, value: Any, max_len: int = 300) -> Any:
    """Redact sensitive values and cap oversized string payloads."""

    lowered = key.lower()
    if any(fragment in lowered for fragment in _SENSITIVE_KEY_FRAGMENTS):
        return "[REDACTED]"

    if isinstance(value, str):
        if len(value) > max_len:
            return value[:max_len] + "...[truncated]"
        return value

    if isinstance(value, (int, float, bool)) or value is None:
        return value

    return str(value)[:max_len]


def configure_logging(
    level: str | int | None = None,
) -> logging.Logger:
    """
    Configure structured logging for Codebase Detective.
    Defaults to WARNING unless CODEBASE_DETECTIVE_LOG_LEVEL is set.
    """

    logger = logging.getLogger(LOGGER_NAME)

    if level is None:
        env_level = os.getenv("CODEBASE_DETECTIVE_LOG_LEVEL", "WARNING").upper()
        resolved_level = getattr(logging, env_level, logging.WARNING)
    elif isinstance(level, str):
        resolved_level = getattr(logging, level.upper(), logging.WARNING)
    else:
        resolved_level = level

    logger.setLevel(resolved_level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        logger.addHandler(handler)

    return logger


def log_event(
    event: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit a structured, secret-safe log event."""

    logger = configure_logging()
    if not logger.isEnabledFor(level):
        return

    payload = {"event": event}
    for key, value in fields.items():
        if value is not None:
            payload[key] = _sanitize_value(key, value)

    logger.log(level, json.dumps(payload, ensure_ascii=False, default=str))


def is_langsmith_enabled() -> bool:
    """Return True when LangSmith tracing is explicitly enabled via env vars."""

    for var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        if os.getenv(var, "").strip().lower() in {"1", "true", "yes"}:
            return True
    return False
