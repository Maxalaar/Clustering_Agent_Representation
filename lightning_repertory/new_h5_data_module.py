import h5py
import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset
import random


class H5Dataset(Dataset):
    """Custom Dataset to load samples from an HDF5 file."""

    def __init__(self, h5_path: str, data_key: str, target_key: str, indices: list = None):
        super().__init__()
        self.h5_path = h5_path
        self.data_key = data_key
        self.target_key = target_key
        self.indices = indices
        self._file = None
        self._data = None
        self._targets = None

    def _init_file(self):
        if self._file is None:
            # Use libver 'latest' for better SWMR support
            self._file = h5py.File(self.h5_path, 'r', libver='latest')
            self._data = torch.from_numpy(self._file[self.data_key][:]).float()
            self._targets = torch.from_numpy(self._file[self.target_key][:]).float()
            if self.indices is None:
                self.indices = np.arange(len(self._data))

    def __len__(self):
        self._init_file()
        return len(self.indices)

    def __getitem__(self, idx):
        self._init_file()

        # actual_idx = self.indices[idx]
        actual_idx = random.choice(self.indices)

        # Use numpy array slicing directly with torch conversion
        data = self._data[actual_idx]
        target = self._targets[actual_idx]

        return data, target

    def __del__(self):
        """Ensure the HDF5 file is closed when the dataset is destroyed."""
        if self._file is not None:
            self._file.close()


class NewH5DataModule(pl.LightningDataModule):
    """LightningDataModule for HDF5 datasets with input/output shape attributes."""

    def __init__(
            self,
            h5_path: str,
            data_key: str = "data",
            target_key: str = "target",
            batch_size: int = 32,
            train_ratio: float = 0.8,
            val_ratio: float = 0.1,
            test_ratio: float = 0.1,
            num_workers: int = 4,
            seed: int = 42,
    ):
        super().__init__()
        self.h5_path = h5_path
        self.data_key = data_key
        self.target_key = target_key
        self.batch_size = batch_size
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.num_workers = num_workers
        self.seed = seed

        # Initialize shape attributes
        self.input_shape = None
        self.output_shape = None

        self.train_indices = None
        self.val_indices = None
        self.test_indices = None

    def setup(self, stage: str = None):
        """Extract dataset shapes and split indices."""
        with h5py.File(self.h5_path, "r") as f:
            data_ds = f[self.data_key]
            target_ds = f[self.target_key]

            # Extract input/output shapes
            self.input_shape = data_ds.shape[1:]  # Exclude batch dimension
            self.output_shape = target_ds.shape[1:]

            # Split indices
            data_len = len(data_ds)
            indices = np.arange(data_len)
            rng = np.random.default_rng(self.seed)
            rng.shuffle(indices)

            train_end = int(self.train_ratio * data_len)
            val_end = train_end + int(self.val_ratio * data_len)

            self.train_indices = indices[:train_end]
            self.val_indices = indices[train_end:val_end]
            self.test_indices = indices[val_end:]

    def _create_dataloader(self, dataset, shuffle=False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=True,  # Enable memory pinning
            prefetch_factor=2 if self.num_workers > 0 else None,
        )

    def train_dataloader(self):
        return self._create_dataloader(
            H5Dataset(
                h5_path=self.h5_path,
                data_key=self.data_key,
                target_key=self.target_key,
                indices=self.train_indices,
            ),
            shuffle=True
        )

    def validation_dataloader(self):
        return self._create_dataloader(
            H5Dataset(
                h5_path=self.h5_path,
                data_key=self.data_key,
                target_key=self.target_key,
                indices=self.val_indices,
            )
        )

    def test_dataloader(self):
        return DataLoader(
            H5Dataset(
                h5_path=self.h5_path,
                data_key=self.data_key,
                target_key=self.target_key,
                indices=self.test_indices,
            ),
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )