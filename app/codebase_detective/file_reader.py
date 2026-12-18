
import ast
from dataclasses import dataclass
from pathlib import Path

from .scanner import (
    EXTENSION_TO_LANGUAGE,
    SPECIAL_FILENAMES,
    is_sensitive_file,
)


MAX_READ_SIZE_BYTES = 1_000_000


@dataclass(frozen=True)
class CodeSymbol:
    """Represents a function, class or method in source code."""

    name: str
    kind: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class CodeFile:
    """Represents the contents and structure of a source file."""

    relative_path: str
    language: str
    content: str
    total_lines: int
    symbols: list[CodeSymbol]
    parse_error: str | None = None


class SymbolVisitor(ast.NodeVisitor):
    """Find function and class definitions in Python code."""

    def __init__(self):
        self.symbols = []
        self.scope = []

    def _visit_definition(self, node, kind: str):
        qualified_name = ".".join(self.scope + [node.name])

        decorator_lines = [
            decorator.lineno
            for decorator in getattr(node, "decorator_list", [])
        ]

        start_line = min([node.lineno] + decorator_lines)
        end_line = getattr(node, "end_lineno", node.lineno)

        self.symbols.append(
            CodeSymbol(
                name=qualified_name,
                kind=kind,
                start_line=start_line,
                end_line=end_line,
            )
        )

        # Enter this definition's scope so nested definitions
        # receive their correct qualified names.
        self.scope.append(node.name)

        self.generic_visit(node)

        # Leave the current definition's scope.
        self.scope.pop()

    def visit_ClassDef(self, node):
        self._visit_definition(node, "class")

    def visit_FunctionDef(self, node):
        self._visit_definition(node, "function")

    def visit_AsyncFunctionDef(self, node):
        self._visit_definition(node, "async function")


def extract_python_symbols(content: str):
    """Extract class and function information using Python AST."""

    try:
        syntax_tree = ast.parse(content)

    except SyntaxError as error:
        return [], (
            f"{error.msg} at line {error.lineno}"
            if error.lineno
            else error.msg
        )

    visitor = SymbolVisitor()
    visitor.visit(syntax_tree)

    visitor.symbols.sort(
        key=lambda symbol: (
            symbol.start_line,
            symbol.end_line,
        )
    )

    return visitor.symbols, None


def read_source_file(
    repository_path: str | Path,
    relative_path: str | Path,
    max_file_size_bytes: int = MAX_READ_SIZE_BYTES,
) -> CodeFile:
    """
    Read one source file from a repository.

    The function:
    - Restricts access to the repository.
    - Rejects sensitive files and symbolic links.
    - Rejects oversized and binary files.
    - Preserves source line numbering.
    - Extracts Python functions and classes.
    """

    if max_file_size_bytes <= 0:
        raise ValueError("Maximum file size must be positive.")

    root = Path(repository_path).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"Repository does not exist: {root}"
        )

    if not root.is_dir():
        raise NotADirectoryError(
            f"Expected a repository directory: {root}"
        )

    requested_path = Path(relative_path)

    # Only allow relative paths inside the repository.
    if (
        requested_path.is_absolute()
        or ".." in requested_path.parts
        or not requested_path.parts
    ):
        raise ValueError(
            "File path must be relative to the repository."
        )

    file_path = root

    # Reject symbolic links in every path component.
    for part in requested_path.parts:
        file_path = file_path / part

        if file_path.is_symlink():
            raise ValueError(
                "Symbolic links are not allowed."
            )

    file_path = file_path.resolve(strict=True)

    # Verify that the resolved path remains inside the repository.
    try:
        file_path.relative_to(root)

    except ValueError as error:
        raise ValueError(
            "File is outside the repository."
        ) from error

    if not file_path.is_file():
        raise IsADirectoryError(
            f"Expected a file: {file_path}"
        )

    if is_sensitive_file(file_path.name):
        raise ValueError(
            "Sensitive files cannot be read."
        )

    language = SPECIAL_FILENAMES.get(
        file_path.name.lower()
    )

    if language is None:
        language = EXTENSION_TO_LANGUAGE.get(
            file_path.suffix.lower()
        )

    if language is None:
        raise ValueError(
            f"Unsupported file type: {file_path.suffix}"
        )

    if file_path.stat().st_size > max_file_size_bytes:
        raise ValueError(
            "File exceeds the maximum allowed size."
        )

    # Read only up to the allowed limit plus one byte.
    # This also protects against a file growing after stat().
    with file_path.open("rb") as source_file:
        raw_content = source_file.read(
            max_file_size_bytes + 1
        )

    if len(raw_content) > max_file_size_bytes:
        raise ValueError(
            "File exceeds the maximum allowed size."
        )

    # A null byte is a useful basic indicator of binary content.
    if b"\x00" in raw_content:
        raise ValueError(
            "Binary files cannot be read as source code."
        )

    # Decode as UTF-8. utf-8-sig also handles a UTF-8 BOM.
    content = raw_content.decode("utf-8-sig")

    total_lines = len(content.splitlines())

    symbols = []
    parse_error = None

    # AST is applicable to Python source files only.
    if language == "Python":
        symbols, parse_error = extract_python_symbols(
            content
        )

    return CodeFile(
        relative_path=requested_path.as_posix(),
        language=language,
        content=content,
        total_lines=total_lines,
        symbols=symbols,
        parse_error=parse_error,
    )
