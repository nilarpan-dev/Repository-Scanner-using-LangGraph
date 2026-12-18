
import hashlib
from dataclasses import dataclass

from .file_reader import CodeFile


@dataclass(frozen=True)
class CodeChunk:
    """A searchable piece of source code."""

    chunk_id: str
    source_path: str
    language: str
    content: str
    start_line: int
    end_line: int
    chunk_type: str
    symbol: str | None = None


def create_chunk(
    code_file: CodeFile,
    content: str,
    start_line: int,
    end_line: int,
    chunk_type: str,
    symbol: str | None = None,
) -> CodeChunk:
    """Create a chunk with a deterministic identifier."""

    identifier_source = (
        f"{code_file.relative_path}:"
        f"{start_line}:"
        f"{end_line}:"
        f"{content}"
    )

    chunk_id = hashlib.sha256(
        identifier_source.encode("utf-8")
    ).hexdigest()[:16]

    return CodeChunk(
        chunk_id=chunk_id,
        source_path=code_file.relative_path,
        language=code_file.language,
        content=content,
        start_line=start_line,
        end_line=end_line,
        chunk_type=chunk_type,
        symbol=symbol,
    )


def append_range_chunks(
    chunks: list[CodeChunk],
    code_file: CodeFile,
    lines: list[str],
    start_line: int,
    end_line: int,
    max_lines: int,
    overlap_lines: int,
    chunk_type: str,
    symbol: str | None = None,
) -> None:
    """
    Split a line range into chunks while preserving line numbers.

    Leading and trailing blank lines are excluded.
    """

    # Remove unnecessary blank lines from the boundaries.
    while (
        start_line <= end_line
        and not lines[start_line - 1].strip()
    ):
        start_line += 1

    while (
        end_line >= start_line
        and not lines[end_line - 1].strip()
    ):
        end_line -= 1

    if start_line > end_line:
        return

    chunk_start = start_line

    while chunk_start <= end_line:

        chunk_end = min(
            chunk_start + max_lines - 1,
            end_line,
        )

        content = "\n".join(
            lines[chunk_start - 1:chunk_end]
        )

        if content.strip():
            chunks.append(
                create_chunk(
                    code_file=code_file,
                    content=content,
                    start_line=chunk_start,
                    end_line=chunk_end,
                    chunk_type=chunk_type,
                    symbol=symbol,
                )
            )

        if chunk_end == end_line:
            break

        # Move forward while retaining the configured overlap.
        chunk_start = chunk_end - overlap_lines + 1


def chunk_code_file(
    code_file: CodeFile,
    max_lines: int = 80,
    overlap_lines: int = 10,
) -> list[CodeChunk]:
    """
    Split a source file into searchable code chunks.

    Python:
        Uses top-level classes and functions as semantic boundaries.

    Other languages:
        Uses line-based chunking until language-specific parsers
        are introduced.
    """

    if max_lines <= 0:
        raise ValueError("Maximum chunk size must be positive.")

    if overlap_lines < 0 or overlap_lines >= max_lines:
        raise ValueError(
            "Overlap must be non-negative and smaller than max_lines."
        )

    lines = code_file.content.splitlines()

    if not lines:
        return []

    chunks: list[CodeChunk] = []

    # For languages without AST support, split by line ranges.
    if code_file.language != "Python":

        append_range_chunks(
            chunks=chunks,
            code_file=code_file,
            lines=lines,
            start_line=1,
            end_line=len(lines),
            max_lines=max_lines,
            overlap_lines=overlap_lines,
            chunk_type="file",
        )

        return chunks

    # Keep only top-level definitions.
    # Nested methods and functions are already included
    # inside their enclosing class or function.
    top_level_symbols = [
        symbol
        for symbol in code_file.symbols
        if "." not in symbol.name
    ]

    top_level_symbols.sort(
        key=lambda symbol: symbol.start_line
    )

    current_line = 1

    for symbol in top_level_symbols:

        # Capture imports, constants, comments and other
        # module-level code before this definition.
        if symbol.start_line > current_line:

            append_range_chunks(
                chunks=chunks,
                code_file=code_file,
                lines=lines,
                start_line=current_line,
                end_line=symbol.start_line - 1,
                max_lines=max_lines,
                overlap_lines=overlap_lines,
                chunk_type="module",
            )

        # Keep a class or function together when possible.
        # Large definitions are split into overlapping chunks.
        append_range_chunks(
            chunks=chunks,
            code_file=code_file,
            lines=lines,
            start_line=symbol.start_line,
            end_line=symbol.end_line,
            max_lines=max_lines,
            overlap_lines=overlap_lines,
            chunk_type=symbol.kind,
            symbol=symbol.name,
        )

        current_line = symbol.end_line + 1

    # Capture any remaining module-level code at the end.
    if current_line <= len(lines):

        append_range_chunks(
            chunks=chunks,
            code_file=code_file,
            lines=lines,
            start_line=current_line,
            end_line=len(lines),
            max_lines=max_lines,
            overlap_lines=overlap_lines,
            chunk_type="module",
        )

    chunks.sort(
        key=lambda chunk: (
            chunk.start_line,
            chunk.end_line,
        )
    )

    return chunks
