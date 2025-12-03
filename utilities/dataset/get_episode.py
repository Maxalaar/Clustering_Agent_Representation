from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import pyarrow.parquet as pq
from pandas import DataFrame

from utilities.dataset.process_value import process_value


def get_episode(
        dataset_directory: Path,
        episode_index: int,
        column_names: Optional[list] = None
):
    """
    Load in RAM a full episode from a folder containing .parquet files.
    Each parquet represents one episode.

    Args:
        dataset_directory: Path to the folder containing .parquet files.
        episode_index: Index (sorted order) of the episode to load.
        column_names: Optional list of columns to load. If None, reads all columns.

    Returns:
        A dictionary {column_name: list of processed values}
        representing the full episode.
    """

    dataset_directory = Path(dataset_directory)

    # Check directory
    if not dataset_directory.exists():
        raise ValueError(f"The path {dataset_directory} does not exist.")

    # List all parquet files
    parquet_files = sorted(dataset_directory.glob("*.parquet"))
    if not parquet_files:
        raise ValueError(f"No .parquet files found in {dataset_directory}")

    # Check bounds
    if episode_index < 0 or episode_index >= len(parquet_files):
        raise IndexError(f"episode_index {episode_index} is out of range "
                         f"(0 to {len(parquet_files)-1})")

    # Select the file of the episode
    episode_path = parquet_files[episode_index]

    # Read with optional columns
    table = pq.read_table(episode_path, columns=column_names)

    # Convert to pandas for easier processing
    df: DataFrame = table.to_pandas()

    # Apply process_value to each element.
    # If process_value works on numpy arrays → utilisez applymap vectorisé.
    episode = {}

    for column_name in df.columns:
        processed_values = [process_value(v) for v in df[column_name]]
        episode[column_name] = np.stack(processed_values, axis=0)

    return tuple(episode[col] for col in df.columns)
