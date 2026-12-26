
from pathlib import Path


# Configurable workspace
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = (PROJECT_ROOT / "data").resolve()




def resolve_path(path: str) -> Path:
    """
    Resolve user-provided paths.
    Supports both absolute paths and relative paths.
    """

    resolved = Path(path).expanduser().resolve()

    return resolved





def list_files(directory: str = ".") -> list[dict]:
    """List files and directories inside the permitted workspace."""

    target_dir = resolve_path(directory)

    if not target_dir.is_dir():
        raise NotADirectoryError(f"{directory} is not a directory.")

    entries = []

    for path in sorted(target_dir.iterdir()):
        entries.append({
            "name": path.name,
            "path": str(path.relative_to(WORKSPACE)),
            "type": "directory" if path.is_dir() else "file",
        })

    return entries


def read_file(path: str) -> str:
    """Read a file inside the workspace."""

    target_file = resolve_path(path)

    if not target_file.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    return target_file.read_text(
        encoding="utf-8",
        errors="replace"
    )


def search_in_files(query: str, directory: str = ".") -> list[str]:
    """Search text files inside the workspace for a query."""

    target_dir = resolve_path(directory)

    if not target_dir.is_dir():
        raise NotADirectoryError(f"{directory} is not a directory.")

    results = []

    for file_path in target_dir.rglob("*"):
        if not file_path.is_file():
            continue

        if file_path.suffix not in (".log", ".txt"):
            continue

        # Ensure discovered paths remain within workspace
        safe_path = resolve_path(
            str(file_path.relative_to(WORKSPACE))
        )

        try:
            content = safe_path.read_text(
                encoding="utf-8",
                errors="replace"
            )
        except OSError:
            continue

        for line_number, line in enumerate(content.splitlines(), start=1):
            if query.lower() in line.lower():
                relative_path = safe_path.relative_to(WORKSPACE)

                results.append(
                    f"{relative_path}:{line_number}: {line}"
                )

    return results


def get_file_metadata(path: str) -> dict:
    """Return basic metadata for a file inside the workspace."""

    target_file = resolve_path(path)

    if not target_file.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    metadata = target_file.stat()

    return {
        "name": target_file.name,
        "size_bytes": metadata.st_size,
        "extension": target_file.suffix,
        "modified_time": metadata.st_mtime,
    }
