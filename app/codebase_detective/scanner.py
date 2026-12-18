
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


# Directories that generally contain generated files,
# dependencies, caches or version-control information.
EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    ".idea",
    ".vscode",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "site-packages",
    "dist",
    "build",
    "target",
    "coverage",
    ".next",
    ".nuxt",
    ".terraform",
    "vendor",
    ".cache",
}


# Files that may contain credentials or private keys.
SENSITIVE_FILENAMES = {
    ".env",
    "credentials",
    "credentials.json",
    "secrets",
    "secrets.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
    "cargo.lock",
}

SENSITIVE_EXTENSIONS = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".sqlite",
    ".sqlite-wal",
    ".sqlite-shm",
    ".sqlite-journal",
    ".db",
}


# Programming languages and useful repository file types.
EXTENSION_TO_LANGUAGE = {
    ".py": "Python",
    ".go": "Go",
    ".js": "JavaScript",
    ".jsx": "JavaScript React",
    ".ts": "TypeScript",
    ".tsx": "TypeScript React",
    ".java": "Java",
    ".kt": "Kotlin",
    ".rs": "Rust",
    ".c": "C",
    ".h": "C/C++ Header",
    ".cpp": "C++",
    ".hpp": "C++ Header",
    ".cs": "C#",
    ".php": "PHP",
    ".rb": "Ruby",
    ".swift": "Swift",
    ".scala": "Scala",
    ".sh": "Shell",
    ".sql": "SQL",
    ".html": "HTML",
    ".css": "CSS",
    ".scss": "SCSS",
    ".json": "JSON",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".toml": "TOML",
    ".xml": "XML",
    ".md": "Markdown",
    ".rst": "reStructuredText",
    ".tf": "Terraform",
    ".ini": "INI",
    ".cfg": "Configuration",
    ".properties": "Java Properties",
    ".gradle": "Gradle",
}


SPECIAL_FILENAMES = {
    "dockerfile": "Dockerfile",
    "makefile": "Makefile",
}

# Avoid including excessively large files during scanning.
MAX_FILE_SIZE_BYTES = 1_000_000


@dataclass(frozen=True)
class FileMetadata:
    """Information collected about one repository file."""

    path: str
    extension: str
    language: str
    size_bytes: int


@dataclass
class RepositorySummary:
    """Overview of the scanned repository."""

    root: str
    total_directories: int
    total_files: int
    files_by_language: dict[str, int]
    directories: list[str]
    files: list[FileMetadata]


def is_sensitive_file(filename: str) -> bool:
    """Check whether a filename should be excluded."""

    name = filename.lower()
    extension = Path(name).suffix

    if name == ".env" or name.startswith(".env."):
        return True

    if name in SENSITIVE_FILENAMES:
        return True

    if extension in SENSITIVE_EXTENSIONS:
        return True

    return False


def scan_repository(
    repository_path: str | Path,
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> RepositorySummary:
    """
    Scan a repository and collect its directory and file metadata.

    This function does not read or execute source-code contents.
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
            f"Expected a directory: {root}"
        )

    directories = []
    files = []
    language_counts = Counter()

    for current_root, directory_names, filenames in os.walk(
        root,
        topdown=True,
        followlinks=False,
    ):

        current_directory = Path(current_root)

        # Remove unwanted directories before entering them.
        directory_names[:] = sorted(
            name
            for name in directory_names
            if (
                name.lower() not in EXCLUDED_DIRECTORIES
                and not (current_directory / name).is_symlink()
            )
        )

        # Record directories.
        for directory_name in directory_names:
            directory_path = current_directory / directory_name

            relative_path = directory_path.relative_to(root)

            directories.append(relative_path.as_posix())

        # Inspect files.
        for filename in sorted(filenames):
            if is_sensitive_file(filename):
                continue

            file_path = current_directory / filename

            # Avoid following symbolic links.
            if file_path.is_symlink():
                continue

            extension = file_path.suffix.lower()
            language = SPECIAL_FILENAMES.get(
                filename.lower()
            )

            if language is None:
                language = EXTENSION_TO_LANGUAGE.get(extension)

            # Ignore unsupported file types.
            if language is None:
                continue

            try:
                file_size = file_path.stat().st_size
            except OSError:
                continue

            # Ignore excessively large files.
            if file_size > max_file_size_bytes:
                continue

            relative_path = file_path.relative_to(root)

            metadata = FileMetadata(
                path=relative_path.as_posix(),
                extension=extension or "[no extension]",
                language=language,
                size_bytes=file_size,
            )

            files.append(metadata)
            language_counts[language] += 1

    files.sort(key=lambda file: file.path)

    return RepositorySummary(
        root=str(root),
        total_directories=len(directories),
        total_files=len(files),
        files_by_language=dict(sorted(language_counts.items())),
        directories=sorted(directories),
        files=files,
    )
