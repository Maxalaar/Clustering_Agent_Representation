from pathlib import Path
import h5py
import math
import random
import torch
import pytorch_lightning as pl
import numpy as np
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from typing import Optional, Dict, List, Tuple, Any, Iterator
from utilities.get_h5_shapes import get_h5_shapes


class H5IterableDataset(IterableDataset):
    def __init__(
            self,
            h5_path: Path,
            dataset_names: List[str],
            block_size: int,
            max_blocks_in_memory: int,
            shuffle: bool = True,
    ):
        self.h5_path = h5_path
        self.dataset_names = dataset_names
        self.block_size = block_size
        self.max_blocks_in_memory = max_blocks_in_memory
        self.shuffle = shuffle
        self._total_samples = self._compute_total_samples()

    def _compute_total_samples(self) -> int:
        with h5py.File(self.h5_path, 'r') as f:
            return len(f[self.dataset_names[0]])

    def _get_worker_blocks(self, total_blocks: int) -> List[int]:
        worker_info = get_worker_info()
        if worker_info is None:
            return list(range(total_blocks))

        blocks_per_worker = math.ceil(total_blocks / worker_info.num_workers)
        start = worker_info.id * blocks_per_worker
        end = min(start + blocks_per_worker, total_blocks)
        return list(range(start, end))

    def _load_blocks(self, f: h5py.File, blocks: List[int]) -> Dict[str, List[np.ndarray]]:
        chunk_data = {name: [] for name in self.dataset_names}
        for block_idx in blocks:
            start = block_idx * self.block_size
            end = min(start + self.block_size, self._total_samples)
            for name in self.dataset_names:
                chunk_data[name].append(f[name][start:end])
        return chunk_data

    def _generate_indices(self, blocks: List[int]) -> List[Tuple[int, int]]:
        indices = []
        for block_pos, block_idx in enumerate(blocks):
            block_start = block_idx * self.block_size
            block_end = min(block_start + self.block_size, self._total_samples)
            indices.extend([(block_pos, j) for j in range(block_end - block_start)])
        return indices

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        total_blocks = math.ceil(self._total_samples / self.block_size)
        worker_blocks = self._get_worker_blocks(total_blocks)

        if self.shuffle:
            random.shuffle(worker_blocks)

        with h5py.File(self.h5_path, 'r', libver='latest', swmr=True) as f:
            for i in range(0, len(worker_blocks), self.max_blocks_in_memory):
                current_blocks = worker_blocks[i:i + self.max_blocks_in_memory]
                chunk_data = self._load_blocks(f, current_blocks)
                indices = self._generate_indices(current_blocks)

                if self.shuffle:
                    random.shuffle(indices)

                for block_pos, sample_pos in indices:
                    yield {
                        name: chunk_data[name][block_pos][sample_pos]
                        for name in self.dataset_names
                    }

    def __len__(self) -> int:
        return self._total_samples


class H5DataModule(pl.LightningDataModule):
    def __init__(
            self,
            h5_path: Path,
            dataset_names: List[str],
            batch_size: int,
            num_workers: int,
            block_size: int,
            max_blocks_in_memory: int,
            shuffle: bool = True,
    ):
        super().__init__()
        self.h5_path = h5_path
        self.dataset_names = dataset_names
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.block_size = block_size
        self.max_blocks_in_memory = max_blocks_in_memory
        self.shuffle = shuffle
        self._total_samples = self._compute_total_samples()
        self.shapes = self._compute_shapes()

    def _compute_total_samples(self) -> int:
        with h5py.File(self.h5_path, 'r') as f:
            return len(f[self.dataset_names[0]])

    def _compute_shapes(self) -> Dict[str, Tuple[int, ...]]:
        return {name: get_h5_shapes(self.h5_path, name) for name in self.dataset_names}

    def setup(self, stage: Optional[str] = None):
        pass

    def _create_dataset(self) -> H5IterableDataset:
        return H5IterableDataset(
            h5_path=self.h5_path,
            dataset_names=self.dataset_names,
            block_size=self.block_size,
            max_blocks_in_memory=self.max_blocks_in_memory,
            shuffle=self.shuffle,
        )

    def _create_dataloader(self, dataset: IterableDataset) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            shuffle=False,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._create_dataloader(self._create_dataset())

    def val_dataloader(self) -> DataLoader:
        return self._create_dataloader(self._create_dataset())

    def load_data(
            self,
            number_datas: Optional[int] = None,
            device: Optional[torch.device] = None,
            shuffle: bool = True,
    ) -> Dict[str, torch.Tensor]:
        num_samples = number_datas if number_datas is not None else self._total_samples
        num_samples = min(num_samples, self._total_samples)
        indices = np.random.permutation(num_samples) if shuffle else np.arange(num_samples)

        data = {}
        with h5py.File(self.h5_path, 'r') as f:
            for name in self.dataset_names:
                dataset = f[name][:num_samples]
                if shuffle:
                    dataset = dataset[indices]
                tensor = torch.as_tensor(dataset, device=device)
                data[name] = tensor
        return data