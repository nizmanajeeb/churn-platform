"""Centralized logging configuration for console and persistent file output."""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logging(
    log_level: int = logging.INFO,
    log_file: Optional[Path | str] = None,
    enable_file_logging: bool = True,
) -> logging.Logger:
    """Configures and returns the application logger.

    Both console and optional file handlers are configured with clear formatting
    including timestamps, log levels, and module names.

    Args:
        log_level: Logging verbosity level (default: logging.INFO).
        log_file: Optional path to log file. Defaults to 'reports/pipeline.log'.
        enable_file_logging: Whether to attach a file handler writing to disk.
            Set to False for the API server so prediction requests remain read-only.

    Returns:
        logging.Logger: The configured churn namespace logger.
    """
    logger = logging.getLogger("churn")
    logger.setLevel(log_level)

    # Avoid duplicate handlers if setup_logging is called multiple times
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Optional file handler (used by CLI training/evaluation, disabled in API)
    if enable_file_logging:
        if log_file is None:
            log_file = Path("reports") / "pipeline.log"
        else:
            log_file = Path(log_file)

        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
