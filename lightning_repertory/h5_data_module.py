import torch
import h5py
import numpy as np
import pytorch_lightning as pl

from pathlib import Path
from typing import List, Optional, Union, Tuple
from torch.utils.data import DataLoader

from lightning_repertory.h5_dataset import H5Dataset


class H5DataModule(pl.LightningDataModule):
    """
    LightningDataModule gérant un fichier HDF5
    """
    def __init__(
        self,
        h5_path: Union[str, Path],
        dataset_names: List[str],
        batch_size: int = 32,
        train_ratio: float = 0.8,
        validation_ratio: float = 0.1,
        test_ratio: float = 0.1,
        number_workers: int = 4,
        seed: int = 42,
        dtype=None,
    ):
        super().__init__()
        assert abs(train_ratio + validation_ratio + test_ratio - 1.0) < 1e-6, "Ratios incohérents"

        self.h5_path = h5_path
        self.dataset_names = dataset_names
        self.batch_size = batch_size
        self.ratios = (train_ratio, validation_ratio, test_ratio)
        self.number_workers = number_workers
        self.seed = seed
        self.dtype = dtype

        self.number_samples: Optional[int] = None
        self.indices: Optional[np.ndarray] = None
        self.shuffle_indices: Optional[np.ndarray] = None
        self.splits: dict[str, np.ndarray] = {}
        self.shapes: dict[str, tuple[int, ...]] = {}

    # ---------- SPLIT ---------- #
    def setup(self, stage: str | None = None):
        if self.splits:
            return

        with h5py.File(self.h5_path, "r") as f:
            first_dataset = f[self.dataset_names[0]]
            self.number_samples = len(first_dataset)
            self.indices = np.arange(self.number_samples)
            self.shuffle_indices = self.indices.copy()

            # Save shapes (excluding batch dimension)
            for name in self.dataset_names:
                if name not in f:
                    raise KeyError(f"Dataset {name} not found in file.")
                self.shapes[name] = f[name].shape[1:]

            # Create split indices
            rng = np.random.default_rng(self.seed)
            rng.shuffle(self.shuffle_indices)

            train_end = int(self.ratios[0] * self.number_samples)
            val_end = train_end + int(self.ratios[1] * self.number_samples)

            self.splits["train"] = self.shuffle_indices[:train_end]
            self.splits["validation"] = self.shuffle_indices[train_end:val_end]
            self.splits["test"] = self.shuffle_indices[val_end:]

    # ---------- DataLoaders ---------- #
    def _dataloader(self, split: str, shuffle: bool) -> DataLoader:
        dataset = H5Dataset(
            h5_path=self.h5_path,
            dataset_names=self.dataset_names,
            indices=self.splits[split],
            dtype=self.dtype,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.number_workers,
            persistent_workers=self.number_workers > 0,
            pin_memory=True,
            prefetch_factor=2 if self.number_workers > 0 else None,
        )

    def train_dataloader(self):
        return self._dataloader("train", shuffle=True)

    def validation_dataloader(self):
        return self._dataloader("validation", shuffle=False)

    def test_dataloader(self):
        return self._dataloader("test", shuffle=False)

    def load_data(
            self,
            number_datas: int,
            split: str = "train",
            device: Optional[torch.device] = None,
            random_indices: bool = True,
    ) -> Tuple[torch.Tensor, ...]:
        self.setup()

        if random_indices:
            split_indices = self.splits[split]
            indices = split_indices[:number_datas]
        else:
            indices = self.indices[:number_datas]

        dataset = H5Dataset(
            h5_path=self.h5_path,
            dataset_names=self.dataset_names,
            indices=indices,
            dtype=self.dtype,
        )

        # Load data
        batch = [dataset[i] for i in range(len(dataset))]
        transposed = list(zip(*batch))
        stacked = tuple(torch.stack(tensors, dim=0) for tensors in transposed)

        if device is not None:
            stacked = tuple(t.to(device) for t in stacked)

        return stacked
