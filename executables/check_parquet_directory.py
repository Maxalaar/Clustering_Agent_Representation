import argparse
from pathlib import Path

from utilities.dataset.delete_invalid_parquet import delete_invalid_parquet
from utilities.dataset.summarize_parquet_directory import summarize_parquet_directory

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Provide information about the dataset composed of parquet files stored in a directory.')

    parser.add_argument(
        '--directory_path',
        type=str,
        help="The path of the  (e.g., './experiments/atari/cartpole/datasets/base/version_0/trajectory/')"
    )
    arguments = parser.parse_args()
    directory_path = Path(arguments.directory_path)

    delete_invalid_parquet(directory_path)
    summarize_parquet_directory(directory_path)