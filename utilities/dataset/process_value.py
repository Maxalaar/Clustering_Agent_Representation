import base64
import io
import warnings
from typing import Any
import numpy as np


def process_value(value: Any) -> np.ndarray:
    """
    Process a single cell value from the Parquet file.
    Handles base64-encoded numpy arrays stored as bytes.

    Args:
        value: Raw value from parquet file (can be bytes or any other type)

    Returns:
        Numpy array representation of the value
    """
    # Check if value is stored as bytes (likely base64-encoded numpy array)
    if isinstance(value, bytes):
        try:
            # Decode base64 and load as numpy array
            value_bytes = base64.b64decode(value)
            return np.load(io.BytesIO(value_bytes), allow_pickle=False)
        except Exception as e:
            warnings.warn(f"Failed to decode bytes: {e}")
            return np.array([])
    else:
        # For non-bytes values, convert directly to numpy array
        return np.array(value)