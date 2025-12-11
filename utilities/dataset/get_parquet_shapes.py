from pathlib import Path
import base64
import pyarrow.parquet as pq
import numpy as np
import io

from utilities.dataset.process_value import process_value


def get_parquet_shape(directory_path: Path, column_name: str):
    # Trouver le premier fichier parquet
    parquet_files = list(directory_path.glob("*.parquet"))
    if not parquet_files:
        raise ValueError(f"No parquet files found in {directory_path}")

    first_file = parquet_files[0]

    # Ouvrir le fichier Parquet
    parquet_file = pq.ParquetFile(first_file)

    if parquet_file.num_row_groups == 0:
        raise ValueError(f"No row groups in {first_file}")

    # Lire uniquement le premier row group
    table = parquet_file.read_row_group(0, columns=[column_name])

    if table.num_rows == 0:
        raise ValueError(f"No data in the first row group of {first_file}")

    # Prendre uniquement la première ligne
    sample = table[column_name][0].as_py()
    sample_type = table[column_name].type
    shape = process_value(sample).shape

    return shape
