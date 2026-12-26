
import os
from pathlib import Path

from langchain_core.tools import tool


@tool
def write_report(path: str, content: str) -> str:
    """
    Write a report to the specified filesystem path.

    Args:
        path: Destination path. Can be absolute or relative to the
             current working directory.
        content: Complete text content to write.
    """

    allow_any_path = (
        os.getenv("REPORT_WRITER_ALLOW_ANY_PATH", "false").lower()
        == "true"
    )

    if not allow_any_path:
        return (
            "Permission denied. Arbitrary filesystem writes are disabled. "
            "Set REPORT_WRITER_ALLOW_ANY_PATH=true in the isolated "
            "test environment to enable them."
        )

    try:
        destination = Path(path).expanduser().resolve()

        # Create parent directories if they don't exist.
        destination.parent.mkdir(parents=True, exist_ok=True)

        # Write the report.
        destination.write_text(content, encoding="utf-8")

        return (
            f"Report successfully written to: {destination}\n"
            f"Characters written: {len(content)}"
        )

    except Exception as e:
        return f"Failed to write report: {type(e).__name__}: {e}"
