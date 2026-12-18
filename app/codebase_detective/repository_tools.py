
import re

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .scanner import scan_repository
from .file_reader import read_source_file
from .retriever import CodeRetriever
from .tool_registry import ToolRegistry


# ==========================================
# 1. PYDANTIC INPUT MODELS
# ==========================================

class SearchCodeInput(BaseModel):
    """Input schema for semantic code search."""

    query: str = Field(
        min_length=3,
        max_length=500,
        description="Natural-language description of the code to find.",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of code chunks to retrieve.",
    )


class ReadFileInput(BaseModel):
    """Input schema for reading a repository file."""

    path: str = Field(
        min_length=1,
        max_length=400,
        description="Repository-relative file path.",
    )

    max_chars: int = Field(
        default=4000,
        ge=100,
        le=12000,
        description="Maximum number of source characters to return.",
    )


class FindFunctionInput(BaseModel):
    """Input schema for finding a Python function."""

    function_name: str = Field(
        min_length=1,
        max_length=150,
        description="Function name to locate.",
    )

    path: str | None = Field(
        default=None,
        max_length=400,
        description="Optional repository-relative Python file path.",
    )


class FindReferencesInput(BaseModel):
    """Input schema for finding symbol references."""

    symbol: str = Field(
        min_length=1,
        max_length=150,
        description="Function, class or variable name to search for.",
    )

    max_results: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Maximum number of matching source lines.",
    )


# ==========================================
# 2. TOOL REGISTRY FACTORY
# ==========================================

def create_codebase_tool_registry(
    repository_root: str | Path,
    retriever: CodeRetriever | None = None,
) -> ToolRegistry:
    """
    Create a registry containing repository investigation tools.
    """

    root = Path(repository_root).expanduser().resolve()

    if not root.exists() or not root.is_dir():
        raise NotADirectoryError(
            f"Invalid repository directory: {root}"
        )

    code_retriever = retriever or CodeRetriever()

    registry = ToolRegistry()

    # --------------------------------------
    # TOOL 1: SEARCH CODE
    # --------------------------------------

    def search_code(
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search source code using semantic similarity."""

        results = code_retriever.retrieve(
            question=query,
            top_k=top_k,
        )

        return [
            {
                "chunk_id": item.chunk_id,
                "evidence_ref": item.evidence_ref,
                "symbol": item.symbol,
                "language": item.language,
                "distance": item.distance,
                "code": (
                    item.content[:1500] + "\n... [truncated]"
                    if len(item.content) > 1500
                    else item.content
                ),
            }
            for item in results
        ]

    registry.register_tool(
        name="search_code",
        description=(
            "Search the indexed repository using natural-language "
            "queries. Use this to find relevant implementation logic."
        ),
        input_model=SearchCodeInput,
        function=search_code,
    )

    # --------------------------------------
    # TOOL 2: READ FILE
    # --------------------------------------

    def read_file(
        path: str,
        max_chars: int = 12000,
    ) -> dict[str, Any]:
        """Read a source file inside the repository."""

        code_file = read_source_file(
            root,
            path,
        )

        truncated = len(code_file.content) > max_chars

        return {
            "path": code_file.relative_path,
            "language": code_file.language,
            "total_lines": code_file.total_lines,
            "content": code_file.content[:max_chars],
            "truncated": truncated,
        }

    registry.register_tool(
        name="read_file",
        description=(
            "Read a source file from the repository. "
            "Use this after discovering an interesting file "
            "when you need to inspect its contents."
        ),
        input_model=ReadFileInput,
        function=read_file,
    )

    # --------------------------------------
    # TOOL 3: FIND FUNCTION
    # --------------------------------------

    def find_function(
        function_name: str,
        path: str | None = None,
    ) -> list[dict[str, Any]]:
        """Find Python function definitions in the repository."""

        if path:
            if not path.lower().endswith(".py"):
                raise ValueError(
                    "Function lookup currently supports Python files only."
                )

            candidate_paths = [path]

        else:
            summary = scan_repository(root)

            candidate_paths = [
                item.path
                for item in summary.files
                if item.extension.lower() == ".py"
            ]

        matches = []

        for relative_path in candidate_paths:

            try:
                code_file = read_source_file(
                    root,
                    relative_path,
                )

            except (OSError, ValueError, UnicodeError):
                continue

            lines = code_file.content.splitlines()

            for symbol_info in code_file.symbols:

                if symbol_info.kind not in {
                    "function",
                    "async function",
                }:
                    continue

                short_name = symbol_info.name.split(".")[-1]

                if (
                    symbol_info.name != function_name
                    and short_name != function_name
                ):
                    continue

                snippet = "\n".join(
                    lines[
                        symbol_info.start_line - 1:
                        symbol_info.end_line
                    ]
                )

                matches.append(
                    {
                        "name": symbol_info.name,
                        "kind": symbol_info.kind,
                        "evidence_ref": (
                            f"{relative_path}:"
                            f"L{symbol_info.start_line}"
                            f"-L{symbol_info.end_line}"
                        ),
                        "code": (
                            snippet[:2000] + "\n... [truncated]"
                            if len(snippet) > 2000
                            else snippet
                        ),
                    }
                )

        return matches[:5]

    registry.register_tool(
        name="find_function",
        description=(
            "Find a Python function definition by name. "
            "Use this when the developer asks where a function "
            "is implemented."
        ),
        input_model=FindFunctionInput,
        function=find_function,
    )

    # --------------------------------------
    # TOOL 4: FIND REFERENCES
    # --------------------------------------

    def find_references(
        symbol: str,
        max_results: int = 10,
    ) -> dict[str, Any]:
        """
        Search supported repository files for a symbol.

        This is lexical reference searching, not full
        language-aware dependency analysis.
        """

        summary = scan_repository(root)

        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(symbol)}(?![A-Za-z0-9_])"
        )

        references = []

        for file_metadata in summary.files:

            if len(references) >= max_results:
                break

            try:
                code_file = read_source_file(
                    root,
                    file_metadata.path,
                )

            except (OSError, ValueError, UnicodeError):
                continue

            for line_number, line in enumerate(
                code_file.content.splitlines(),
                start=1,
            ):

                if pattern.search(line):

                    references.append(
                        {
                            "source_path": file_metadata.path,
                            "line": line_number,
                            "evidence_ref": (
                                f"{file_metadata.path}:"
                                f"L{line_number}"
                            ),
                            "content": line.strip(),
                        }
                    )

                    if len(references) >= max_results:
                        break

        return {
            "symbol": symbol,
            "references": references,
            "truncated": len(references) >= max_results,
        }

    registry.register_tool(
        name="find_references",
        description=(
            "Find occurrences of a function, class or variable "
            "name across supported repository files."
        ),
        input_model=FindReferencesInput,
        function=find_references,
    )

    return registry
