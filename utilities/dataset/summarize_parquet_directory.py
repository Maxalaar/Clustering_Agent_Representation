import os
from pathlib import Path

import pyarrow.parquet as pq
import humanize
from statistics import mean

from utilities.dataset.get_parquet_shapes import get_parquet_shape


def summarize_parquet_directory(directory_path: Path):
    parquet_files = [
        os.path.join(root, f)
        for root, _, files in os.walk(directory_path)
        for f in files if f.endswith(".parquet")
    ]

    if not parquet_files:
        print(f"No Parquet files found in {directory_path}")
        return

    total_files = len(parquet_files)

    # Aggregate information
    total_rows = 0
    num_rows_per_file = []
    total_size_bytes = 0
    schema = None

    for file in parquet_files:
        parquet_file = pq.ParquetFile(file)
        metadata = parquet_file.metadata
        num_rows = metadata.num_rows
        total_rows += num_rows
        num_rows_per_file.append(num_rows)
        total_size_bytes += os.path.getsize(file)

        if schema is None:
            schema = parquet_file.schema_arrow

    avg_rows = mean(num_rows_per_file)
    total_size_human = humanize.naturalsize(total_size_bytes, binary=True)

    print()
    print(f"Directory path: {directory_path}")
    print(f"Total number of rows: {total_rows:,}")
    print(f"Total number of files: {total_files}")
    print(f"Average number of rows per file: {avg_rows:,.2f}")
    print(f"Total disk space used: {total_size_human}")
    print()
    print("Column schema:")

    max_name_len = max(len(field.name) for field in schema)
    max_shape_len = max(len(str(get_parquet_shape(directory_path, field.name))) for field in schema)

    for field in schema:
        shape_str = str(get_parquet_shape(directory_path, field.name))
        print(f"  - {field.name:<{max_name_len}}  shape: {shape_str:<{max_shape_len}} | {field.type}")

