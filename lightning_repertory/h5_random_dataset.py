from pathlib import Path
from typing import Optional, List

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def generate_sort_unique_random_values(n, m):
    permutation = torch.randperm(n)
    random_values = permutation[:m]
    sorted_random_values = torch.sort(random_values).values
    return sorted_random_values



class H5RandomDataset(Dataset):
    def __init__(
            self,
            file_path: Path,
            mini_chunk_size: int,
            dataset_names: List[str],
            number_mini_chunk: int = 2,
            shuffle: bool = True,
    ):
        self.file_path: Path = file_path
        self.h5_file = h5py.File(self.file_path, 'r')
        # self.mini_chunk_size: int = mini_chunk_size
        # self.number_mini_chunk: int = number_mini_chunk
        # self.shuffle: bool = shuffle

        self.dataset_names = dataset_names
        self.datasets = [torch.from_numpy(self.h5_file[name][:200_000]) for name in self.dataset_names]

        # Check all datasets have the same length
        first_len = len(self.datasets[0])
        for ds in self.datasets[1:]:
            if len(ds) != first_len:
                raise ValueError(
                    f"Dataset {ds.name} has length {len(ds)}, which does not match the first dataset length {first_len}."
                )
        self.dataset_size = first_len

        # self.chunk = {}
        # self.number_call_current_chunk = 0
        # self.load_data()

        # self.number_call_current_chunk: Optional[int] = None
        # self.number_data_in_chunk: Optional[int] = None
        # self.dataset_chunks: Optional[List[torch.Tensor]] = None

    def load_data(self, data_number: int):
        index = generate_sort_unique_random_values(self.dataset_size, data_number)
        return [dataset[:data_number] for dataset in self.datasets]

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        return tuple(dataset[idx] for dataset in self.datasets)