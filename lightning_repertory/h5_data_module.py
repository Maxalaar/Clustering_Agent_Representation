import h5py
import math
import random
import torch
import pytorch_lightning as pl
from torch.utils.data import IterableDataset, DataLoader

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

        # Split blocks between workers
        blocks_per_worker = math.ceil(total_blocks / worker_info.num_workers)
        worker_id = worker_info.id
        start = worker_id * blocks_per_worker
        end = min(start + blocks_per_worker, total_blocks)
        return list(range(start, end))

    def __iter__(self):
        with h5py.File(self.h5_path, 'r') as f:
            # Get dataset length from first dataset
            total_samples = len(f[self.dataset_names[0]])
            total_blocks = (total_samples + self.block_size - 1) // self.block_size

            # Determine blocks for current worker
            blocks = self._get_worker_blocks(total_blocks)
            if self.shuffle:
                random.shuffle(blocks)

            # Process in chunks of max_blocks_in_memory
            for i in range(0, len(blocks), self.max_blocks_in_memory):
                chunk_blocks = blocks[i:i + self.max_blocks_in_memory]
                chunk_data = {name: [] for name in self.dataset_names}

                # Load all blocks in current chunk
                for block_idx in chunk_blocks:
                    start = block_idx * self.block_size
                    end = min(start + self.block_size, total_samples)
                    for name in self.dataset_names:
                        chunk_data[name].append(f[name][start:end])

                # Create global indices for entire chunk
                indices = []
                for block_pos, block_idx in enumerate(chunk_blocks):
                    start = block_idx * self.block_size
                    end = min(start + self.block_size, total_samples)
                    for j in range(end - start):
                        indices.append((block_pos, j))

                if self.shuffle:
                    random.shuffle(indices)

                # Yield samples from chunk
                for block_pos, sample_pos in indices:
                    yield {
                        name: chunk_data[name][block_pos][sample_pos]
                        for name in self.dataset_names
                    }


class H5DataModule(pl.LightningDataModule):
    def __init__(self, h5_path, dataset_names, batch_size, num_workers,
                 block_size, max_blocks_in_memory, shuffle=True):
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
            self.shapes[dataset_name] = get_h5_shapes(self.h5_path, dataset_name)

    def setup(self, stage=None):
        # Can add train/val/test split logic here if needed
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
            shuffle=False  # Shuffling handled in dataset
        )

    def val_dataloader(self):
        return DataLoader(
            self._create_dataset(),
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            shuffle=False  # Shuffling handled in dataset
        )