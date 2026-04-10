from pathlib import Path
from typing import List, Optional
import torch

from lightning_repertory.parquet_data_module import ParquetDataModule


def get_data(
    dataset_directory: Optional[Path] = None,
    column_names: Optional[List[str]] = None,
    data_number: Optional[int] = None,
    device: torch.device = torch.device('cpu'),
    number_workers: int = 0,
    shuffle: bool = True,
    batch_size: Optional[int] = None,
    datamodule: Optional[ParquetDataModule] = None,
):
    if datamodule is None:
        if dataset_directory is None:
            raise ValueError("Either `datamodule` or `dataset_directory` must be provided.")

        if batch_size is None and data_number is not None:
            effective_batch_size = data_number
        else:
            effective_batch_size = batch_size

        datamodule = ParquetDataModule(
            dataset_directory=dataset_directory,
            batch_size=effective_batch_size,
            num_workers=number_workers,
            shuffle_train=shuffle,
            column_names=column_names,
        )
        owns_datamodule = True
    else:
        owns_datamodule = False

    datamodule.setup()
    loader = datamodule.train_dataloader()

    # Collecter les batches jusqu'à avoir assez de données
    collected = []
    collected_count = 0

    for batch in loader:
        collected.append(batch)

        if isinstance(batch, dict):
            batch_len = len(next(iter(batch.values())))
        elif isinstance(batch, (list, tuple)):
            batch_len = len(batch[0])
        else:
            batch_len = len(batch)

        collected_count += batch_len

        if data_number is not None and collected_count >= data_number:
            break

    if owns_datamodule:
        del datamodule

    # Concatener tous les batches collectés
    first = collected[0]

    if isinstance(first, dict):
        merged = {
            key: torch.cat([b[key] for b in collected], dim=0)
            for key in first
        }
        result = tuple(tensor.to(device) for tensor in merged.values())
    elif isinstance(first, (list, tuple)):
        result = tuple(
            torch.cat([b[i] for b in collected], dim=0).to(device)
            for i in range(len(first))
        )
    else:
        result = torch.cat(collected, dim=0).to(device)

    # Tronquer si on a trop de données
    if data_number is not None:
        if isinstance(result, tuple):
            result = tuple(tensor[:data_number] for tensor in result)
        else:
            result = result[:data_number]

    return result