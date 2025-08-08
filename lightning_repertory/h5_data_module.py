from pathlib import Path

import h5py
import math
import random
import torch
import pytorch_lightning as pl
import numpy as np
from torch.utils.data import IterableDataset, DataLoader
from typing import Optional, Dict, List, Tuple

from utilities.get_h5_shapes import get_h5_shapes


class H5IterableDataset(IterableDataset):
    def __init__(self, h5_path, dataset_names, block_size, max_blocks_in_memory, shuffle=True):
        self.h5_path = h5_path
        self.dataset_names = dataset_names
        self.block_size = block_size
        self.max_blocks_in_memory = max_blocks_in_memory
        self.shuffle = shuffle

    def _get_worker_blocks(self, total_blocks):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:  # Single-process data loading
            return list(range(total_blocks))

        blocks_per_worker = math.ceil(total_blocks / worker_info.num_workers)
        worker_id = worker_info.id
        start = worker_id * blocks_per_worker
        end = min(start + blocks_per_worker, total_blocks)
        return list(range(start, end))

    def __iter__(self):
        with h5py.File(self.h5_path, 'r') as f:
            total_samples = len(f[self.dataset_names[0]])
            total_blocks = (total_samples + self.block_size - 1) // self.block_size

            blocks = self._get_worker_blocks(total_blocks)
            if self.shuffle:
                random.shuffle(blocks)

            for i in range(0, len(blocks), self.max_blocks_in_memory):
                chunk_blocks = blocks[i:i + self.max_blocks_in_memory]
                chunk_data = {name: [] for name in self.dataset_names}

                for block_idx in chunk_blocks:
                    start = block_idx * self.block_size
                    end = min(start + self.block_size, total_samples)
                    for name in self.dataset_names:
                        chunk_data[name].append(f[name][start:end])

                indices = []
                for block_pos, block_idx in enumerate(chunk_blocks):
                    start = block_idx * self.block_size
                    end = min(start + self.block_size, total_samples)
                    for j in range(end - start):
                        indices.append((block_pos, j))

                if self.shuffle:
                    random.shuffle(indices)

                for block_pos, sample_pos in indices:
                    yield {
                        name: chunk_data[name][block_pos][sample_pos]
                        for name in self.dataset_names
                    }


class H5DataModule(pl.LightningDataModule):
    def __init__(self, h5_path: Path, dataset_names: List[str], batch_size: int,
                 num_workers: int, block_size: int, max_blocks_in_memory: int,
                 shuffle: bool = True):
        super().__init__()
        self.h5_path = h5_path
        self.dataset_names = dataset_names
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.block_size = block_size
        self.max_blocks_in_memory = max_blocks_in_memory
        self.shuffle = shuffle

        self.shapes = {}
        for dataset_name in self.dataset_names:
            self.shapes[dataset_name] = get_h5_shapes(Path(self.h5_path), dataset_name)

        # Precompute dataset length
        with h5py.File(self.h5_path, 'r') as f:
            self._total_samples = len(f[self.dataset_names[0]])

    def setup(self, stage: Optional[str] = None):
        pass

    def _create_dataset(self):
        return H5IterableDataset(
            h5_path=self.h5_path,
            dataset_names=self.dataset_names,
            block_size=self.block_size,
            max_blocks_in_memory=self.max_blocks_in_memory,
            shuffle=self.shuffle
        )

    def train_dataloader(self):
        return DataLoader(
            self._create_dataset(),
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            shuffle=False
        )

    def val_dataloader(self):
        return DataLoader(
            self._create_dataset(),
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            shuffle=False  # Shuffling handled in dataset
        )

    def load_data(self, number_datas: Optional[int] = None,
                  device: Optional[torch.device] = None,
                  shuffle: bool = True) -> Dict[str, torch.Tensor]:
        """
        Load data directly into memory as tensors with optional shuffling

        Args:
            number_datas: Number of samples to load (None = load entire dataset)
            device: Torch device to place tensors on (None = keep on CPU)
            shuffle: Whether to shuffle the loaded data

        Returns:
            Dictionary of {dataset_name: tensor} with loaded data
        """
        # Determine actual number of samples to load
        if number_datas is None:
            num_samples = self._total_samples
        else:
            num_samples = min(number_datas, self._total_samples)

        # Generate indices and shuffle if requested
        indices = np.arange(num_samples)
        if shuffle:
            np.random.shuffle(indices)

        data = {}
        with h5py.File(self.h5_path, 'r') as f:
            for name in self.dataset_names:
                # Load either full dataset or specified number of samples
                if number_datas is None:
                    dataset = f[name][:]
                else:
                    dataset = f[name][:num_samples]

                # Apply shuffling if requested
                if shuffle:
                    dataset = dataset[indices]

                # Convert to tensor and move to device
                tensor = torch.tensor(dataset)
                if device is not None:
                    tensor = tensor.to(device)

                data[name] = tensor

        return data
