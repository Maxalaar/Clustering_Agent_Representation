from pathlib import Path
from typing import List, Optional
import torch

from lightning_repertory.parquet_data_module import ParquetDataModule


def get_data(
    dataset_directory: Path,
    column_names: Optional[List[str]] = None,
    data_number: Optional[int] = None,
    device: torch.device = torch.device('cpu'),
    number_workers: int = 0,
    shuffle: bool = True,
    batch_size: Optional[int] = None,
):
    """
    Load data from Parquet files using the ParquetDataModule and return
    one batch of data as a tuple of tensors on the requested device.

    Args:
        dataset_directory: Path to the directory containing .parquet files
        column_names: Optional list of columns to load. If None, all columns are loaded
        data_number: Maximum number of samples to load. If None, uses the default batch size
        device: Device where tensors will be moved (CPU or GPU)
        number_workers: Number of DataLoader workers
        shuffle: Whether to shuffle training data
        batch_size: Optional batch size. If None and data_number is provided, data_number is used

    Returns:
        A tuple containing the tensors of one loaded batch
    """

    effective_batch_size = data_number if batch_size is None and data_number is not None else batch_size

    datamodule = ParquetDataModule(
        dataset_directory=dataset_directory,
        batch_size=effective_batch_size,
        num_workers=number_workers,
        shuffle_train=shuffle,
        column_names=column_names,
    )

    datamodule.setup()

    loader = datamodule.train_dataloader()

    batch = next(iter(loader))

    del datamodule

    if isinstance(batch, dict):
        data = {key: value.to(device) for key, value in batch.items()}
        return tuple(data.values())
    elif isinstance(batch, (list, tuple)):
        return tuple(element.to(device) for element in batch)
    else:
        return batch.to(device)
