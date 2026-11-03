"""Atomic file writing context manager to prevent corrupted or partial file writes."""

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Generator


@contextmanager
def atomic_write(filepath: Path | str, mode: str = "w", encoding: str | None = "utf-8") -> Generator[Path, None, None]:
    """Context manager for writing files atomically.

    Writes output to a temporary sibling file first, then renames it to the
    target path upon successful block exit. If an exception occurs, the temporary
    file is discarded, preventing half-written or corrupted artifacts.

    Args:
        filepath: Final target path.
        mode: File write mode (e.g., 'w' for text, 'wb' for binary).
        encoding: Text encoding (ignored if mode is binary).

    Yields:
        Path: Path to the temporary file to write to.
    """
    target = Path(filepath).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_target = target.with_suffix(f"{target.suffix}.tmp_{os.getpid()}")

    try:
        yield temp_target
        # Atomically replace destination file with completed temp file
        os.replace(temp_target, target)
    except Exception:
        if temp_target.exists():
            try:
                temp_target.unlink()
            except OSError:
                pass
        raise
