import os
from pathlib import Path
import pyarrow.parquet as pq


def delete_invalid_parquet(directory_path: Path):
    """
    Delete all unreadable or corrupted Parquet files in a directory.

    Parameters
    ----------
    directory_path : Path
        Root directory containing .parquet files (search is recursive)
    """

    # Find all .parquet files recursively
    parquet_files = [
        os.path.join(root, f)
        for root, _, files in os.walk(directory_path)
        for f in files if f.endswith(".parquet")
    ]

    if not parquet_files:
        print(f"No Parquet files found in {directory_path}")
        return

    removed_files = []

    for file in parquet_files:
        try:
            # Try to open the parquet file
            pq.ParquetFile(file)

        except Exception as e:
            # If it fails, remove the file
            os.remove(file)
            removed_files.append(file)
            print(f"[REMOVED] Unreadable Parquet file: {file} | Error: {type(e).__name__}")

    if removed_files:
        print(f"Number of removed files: {len(removed_files)}")
    else:
        print("No invalid Parquet files detected.")
