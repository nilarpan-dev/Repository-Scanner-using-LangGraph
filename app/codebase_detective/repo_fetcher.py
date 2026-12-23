import hashlib
import io
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

import httpx


GITHUB_REPO_PATTERN = re.compile(
    r"^https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?:/tree/([^/?#]+))?/?$"
)

MAX_ZIP_BYTES = 50 * 1024 * 1024  # 50 MB safety cap


def parse_github_url(raw_input: str) -> tuple[str, str, str | None] | None:
    """
    Parse a GitHub repository URL into `(owner, repo, branch)`.
    Returns None if `raw_input` is not a GitHub repository URL.
    """

    match = GITHUB_REPO_PATTERN.match(raw_input.strip())
    if not match:
        return None
    owner, repo, branch = match.group(1), match.group(2), match.group(3)
    return owner, repo, branch


def _safe_extract_zip(archive_bytes: bytes, target_dir: Path) -> Path:
    """
    Safely extract a GitHub zipball into `target_dir`, preventing
    zip-slip path traversal and symlinks, and stripping the top-level
    archive wrapper folder.
    """

    temp_extract = target_dir.with_name(target_dir.name + "_staging")
    if temp_extract.exists():
        shutil.rmtree(temp_extract, ignore_errors=True)
    temp_extract.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
            for member in zf.infolist():
                # Skip symlinks (Unix mode 0120000 in upper 16 bits).
                unix_mode = (member.external_attr >> 16) & 0o170000
                if unix_mode == 0o120000:
                    continue

                rel_parts = Path(member.filename).parts
                if not rel_parts:
                    continue
                if ".." in rel_parts or Path(member.filename).is_absolute():
                    raise ValueError(
                        f"Unsafe path in archive: {member.filename}"
                    )

                # Strip GitHub's "<repo>-<sha>/" root wrapper if present.
                stripped_parts = rel_parts[1:] if len(rel_parts) > 1 else rel_parts
                if not stripped_parts:
                    continue

                dest_path = (temp_extract / Path(*stripped_parts)).resolve()
                if not str(dest_path).startswith(str(temp_extract.resolve())):
                    raise ValueError(
                        f"Archive entry escapes target directory: {member.filename}"
                    )

                if member.is_dir():
                    dest_path.mkdir(parents=True, exist_ok=True)
                else:
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src, open(dest_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)

        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        temp_extract.rename(target_dir)
        return target_dir
    except Exception:
        shutil.rmtree(temp_extract, ignore_errors=True)
        raise


def resolve_repository_path(
    repo_input: str | Path,
    *,
    force_refresh: bool = False,
) -> Path:
    """
    Resolve a local repository path or download a public GitHub
    repository URL into `/tmp/codebase_detective_repos/`.
    """

    raw = str(repo_input).strip()
    if not raw:
        raise ValueError("Repository path or GitHub URL cannot be empty.")

    parsed = parse_github_url(raw)
    if parsed is None:
        return Path(raw)

    owner, repo, branch = parsed
    cache_key = hashlib.sha256(
        f"{owner}/{repo}@{branch or 'HEAD'}".encode("utf-8")
    ).hexdigest()[:16]
    cache_root = Path(tempfile.gettempdir()) / "codebase_detective_repos"
    cache_root.mkdir(parents=True, exist_ok=True)
    target_dir = cache_root / f"{repo}_{cache_key}"

    if target_dir.exists() and not force_refresh:
        return target_dir

    zip_url = (
        f"https://api.github.com/repos/{owner}/{repo}/zipball/{branch}"
        if branch
        else f"https://api.github.com/repos/{owner}/{repo}/zipball"
    )

    response = httpx.get(
        zip_url,
        headers={"Accept": "application/vnd.github+json"},
        follow_redirects=True,
        timeout=30.0,
    )
    if response.status_code == 404:
        raise FileNotFoundError(
            f"GitHub repository not found or private: {owner}/{repo}"
        )
    response.raise_for_status()

    if len(response.content) > MAX_ZIP_BYTES:
        raise ValueError(
            "Repository archive exceeds the 50 MB serverless size limit."
        )

    return _safe_extract_zip(response.content, target_dir)
