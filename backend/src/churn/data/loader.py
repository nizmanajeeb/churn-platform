"""Dataset ingestion handling CRLF line endings, fallback to synthetic data, and chunking."""

import logging
from pathlib import Path
from typing import Generator, Optional, Tuple
import pandas as pd

from churn.data.synthetic import generate_synthetic_data
from churn.utils.decorators import timed

logger = logging.getLogger("churn.data")


@timed
def load_data(
    filepath: Path | str,
    fallback_to_synthetic: bool = True,
    seed: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """Loads Telco Customer Churn dataset from disk or falls back to synthetic generation.

    Handles Windows CRLF and Unix LF line endings automatically. If the file is not found
    and `fallback_to_synthetic` is True, logs a clear warning and generates synthetic data.

    Args:
        filepath: Path to the raw CSV file.
        fallback_to_synthetic: If True, generate synthetic data when CSV is absent.
        seed: Random seed for synthetic generation if triggered.

    Returns:
        Tuple[pd.DataFrame, str]: (DataFrame, data_source) where data_source is 'real' or 'synthetic'.

    Raises:
        FileNotFoundError: If file is absent and fallback_to_synthetic is False.
    """
    path = Path(filepath)

    if path.exists():
        logger.info(f"Loading real dataset from: {path.resolve()}")
        # Explicitly open with universal newline support to handle Windows CRLF
        df = pd.read_csv(path, lineterminator=None, encoding="utf-8")
        data_source = "real"
        logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns from real dataset.")
        return df, data_source

    if fallback_to_synthetic:
        logger.warning(
            f"Dataset not found at '{path}'. Falling back to synthetic dataset generation."
        )
        df = generate_synthetic_data(seed=seed)
        data_source = "synthetic"
        return df, data_source

    raise FileNotFoundError(f"Dataset not found at: {path}")


def read_csv_chunks(
    filepath: Path | str,
    chunksize: int = 2000,
) -> Generator[pd.DataFrame, None, None]:
    """Generator yielding DataFrame chunks for memory-efficient streaming.

    Args:
        filepath: Path to CSV.
        chunksize: Number of rows per batch.

    Yields:
        pd.DataFrame: Batch chunk of records.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Cannot stream chunks; file not found at {path}")

    for chunk in pd.read_csv(path, chunksize=chunksize, encoding="utf-8"):
        yield chunk
