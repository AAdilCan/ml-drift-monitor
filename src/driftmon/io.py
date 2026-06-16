"""Loading and basic validation of reference/current datasets.

Supports CSV and Parquet inputs. The loader is intentionally strict: it fails
fast with a clear error rather than silently returning an empty or malformed
frame, since a bad load upstream would otherwise produce meaningless drift
numbers downstream.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

from .logging_utils import get_logger

logger = get_logger(__name__)

PathLike = Union[str, Path]

_CSV_SUFFIXES = {".csv"}
_PARQUET_SUFFIXES = {".parquet", ".pq"}
SUPPORTED_SUFFIXES = _CSV_SUFFIXES | _PARQUET_SUFFIXES


class DataLoadError(Exception):
    """Raised when a dataset cannot be loaded or fails basic validation."""


def load_dataset(path: PathLike, **read_kwargs) -> pd.DataFrame:
    """Load a dataset from CSV or Parquet, inferring the format by suffix.

    Args:
        path: Path to a ``.csv``, ``.parquet`` or ``.pq`` file.
        **read_kwargs: Forwarded to the underlying pandas reader
            (e.g. ``sep`` for CSV).

    Returns:
        The loaded DataFrame.

    Raises:
        DataLoadError: If the path does not exist, the suffix is unsupported,
            the underlying reader fails, or the resulting frame is empty.
    """
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"file not found: {path}")
    if not path.is_file():
        raise DataLoadError(f"not a file: {path}")

    suffix = path.suffix.lower()
    try:
        if suffix in _CSV_SUFFIXES:
            frame = pd.read_csv(path, **read_kwargs)
        elif suffix in _PARQUET_SUFFIXES:
            frame = pd.read_parquet(path, **read_kwargs)
        else:
            raise DataLoadError(
                f"unsupported file type '{suffix}' for {path}; "
                f"expected one of {sorted(SUPPORTED_SUFFIXES)}"
            )
    except DataLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - re-raised as a domain error
        raise DataLoadError(f"failed to read {path}: {exc}") from exc

    if frame.empty:
        raise DataLoadError(f"loaded an empty dataset from {path}")

    logger.debug("loaded %s: %d rows x %d cols", path, len(frame), frame.shape[1])
    return frame


def load_pair(
    reference_path: PathLike,
    current_path: PathLike,
    **read_kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the reference and current datasets together.

    Returns:
        ``(reference, current)`` DataFrames.
    """
    reference = load_dataset(reference_path, **read_kwargs)
    current = load_dataset(current_path, **read_kwargs)
    return reference, current
