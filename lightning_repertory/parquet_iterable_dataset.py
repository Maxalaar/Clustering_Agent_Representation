import base64
import io
import math
import warnings
from pathlib import Path
from typing import Optional, List, Dict, Any, Iterator, Tuple

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset, get_worker_info


class ParquetIterableDataset(IterableDataset):
    """
    Iterable dataset for reading Parquet files efficiently with PyTorch DataLoader.
    Automatically distributes data across multiple workers to avoid duplication.
    Balances the load by distributing rows evenly, especially useful when files
    have different sizes.
    """

    def __init__(
            self,
            dataset_directory: Path,
            column_names: Optional[List[str]] = None,
            shuffle: bool = False,
            chunk_size: int = 10000,
    ):
        """
        Initialize the dataset.

        Args:
            dataset_directory: Path to directory containing .parquet files
            column_names: Optional list of columns to load. If None, loads all columns
            shuffle: Whether to shuffle the data order
            chunk_size: Number of rows per chunk for load balancing across workers
        """
        self.parquet_dir = Path(dataset_directory)
        self.column_names = column_names
        self.shuffle = shuffle
        self.chunk_size = chunk_size

        # Validate that the directory exists
        if not self.parquet_dir.exists():
            raise ValueError(f"The path {self.parquet_dir} does not exist.")

        # Find all parquet files in the directory
        self.parquet_files = sorted(self.parquet_dir.glob("*.parquet"))
        if not self.parquet_files:
            raise ValueError(f"No .parquet files found in {dataset_directory}")

        # Read metadata from all files to get row counts
        self.file_metadata = []
        self.total_rows = 0

        for file_path in self.parquet_files:
            metadata = pq.read_metadata(file_path)
            num_rows = metadata.num_rows
            self.file_metadata.append({
                'path': file_path,
                'num_rows': num_rows
            })
            self.total_rows += num_rows

        print(f"Dataset initialized: {len(self.parquet_files)} files, "
              f"{self.total_rows} total rows")

    def _get_worker_assignment(self) -> List[Tuple[Path, int, int]]:
        """
        Assign specific row ranges to the current worker.
        Each worker gets unique (file_path, start_row, end_row) tuples.
        This ensures no data duplication across workers.

        Returns:
            List of tuples (file_path, start_row, end_row) for this worker
        """
        # Get worker information (None if single-process loading)
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        num_workers = worker_info.num_workers if worker_info else 1

        # Split each file into chunks of approximately chunk_size rows
        all_ranges = []
        for meta in self.file_metadata:
            # Calculate how many chunks we need for this file
            num_ranges = math.ceil(meta['num_rows'] / self.chunk_size)
            rows_per_range = math.ceil(meta['num_rows'] / num_ranges)

            # Create a range tuple for each chunk
            for i in range(num_ranges):
                start_row = i * rows_per_range
                end_row = min((i + 1) * rows_per_range, meta['num_rows'])
                all_ranges.append((meta['path'], start_row, end_row))

        # Optionally shuffle the ranges for randomness
        if self.shuffle:
            rng = np.random.default_rng(seed=42 + worker_id)
            all_ranges = rng.permutation(all_ranges).tolist()

        # Distribute ranges to workers in round-robin fashion
        # Worker 0 gets indices 0, num_workers, 2*num_workers, ...
        # Worker 1 gets indices 1, num_workers+1, 2*num_workers+1, ...
        assigned_ranges = [
            range_info for i, range_info in enumerate(all_ranges)
            if i % num_workers == worker_id
        ]

        # Log assignment information
        total_assigned_rows = sum(end - start for _, start, end in assigned_ranges)
        print(f"Worker {worker_id+1}/{num_workers} assigned {len(assigned_ranges)} chunks "
              f"({total_assigned_rows} rows)")

        return assigned_ranges

    def _process_value(self, value: Any) -> np.ndarray:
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

    def _iter_range(
            self,
            file_path: Path,
            start_row: int,
            end_row: int
    ) -> Iterator[Dict[str, Any]]:
        """
        Iterate over a specific row range within a parquet file.

        Args:
            file_path: Path to the parquet file
            start_row: Starting row index (inclusive)
            end_row: Ending row index (exclusive)

        Yields:
            Dictionary with column names as keys and processed values
        """
        try:
            # Read the entire file (or specified columns only)
            table = pq.read_table(file_path, columns=self.column_names)

            # Extract only the rows we need for this worker
            table_slice = table.slice(start_row, end_row - start_row)

            # Convert to pandas for easier row iteration
            df = table_slice.to_pandas()

            # Iterate through each row
            for _, row in df.iterrows():
                # Process each column value and create a sample dictionary
                sample = {}
                for col_name, value in row.items():
                    sample[col_name] = self._process_value(value)
                yield sample

        except Exception as e:
            # Log errors but continue processing other ranges
            warnings.warn(f"Error reading {file_path} rows {start_row}-{end_row}: {e}")

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        """
        Main iteration method called by PyTorch DataLoader.
        Gets worker assignment and iterates through assigned row ranges.

        Yields:
            Dictionary samples with processed column values
        """
        # Get the row ranges assigned to this worker
        assigned_ranges = self._get_worker_assignment()

        # Iterate through each assigned range
        for file_path, start_row, end_row in assigned_ranges:
            yield from self._iter_range(file_path, start_row, end_row)

    def __len__(self) -> int:
        """
        Return the total number of rows in the entire dataset.
        This enables progress tracking in PyTorch Lightning and other frameworks.

        Returns:
            Total number of rows across all files
        """
        return self.total_rows