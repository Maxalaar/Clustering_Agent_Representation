import h5py
import numpy as np
import torch

from typing import List, Optional, Tuple
from torch.utils.data import Dataset


class H5Dataset(Dataset):
    """
    PyTorch Dataset that serves tuples of tensors from an HDF5 file.

    Parameters
    ----------
    h5_path : str
        Path to the HDF5 file.
    dataset_names : List[str]
        Names of datasets to load (e.g., ["data", "targets"]).
        Returned in the given order.
    indices : Optional[np.ndarray]
        Optional subset of indices (for train/val/test splits).
    dtype : torch.dtype
        Data type of returned tensors (default: torch.float32).
    """
    def __init__(
        self,
        h5_path: str,
        dataset_names: List[str],
        indices: Optional[np.ndarray] = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.h5_path = h5_path
        self.dataset_names = dataset_names
        self.indices = indices
        self.dtype = dtype

        self._datasets: dict[str, torch.Tensor] = {}
        self._all_indices: Optional[np.ndarray] = None
        self._length: Optional[int] = None
        self._file: Optional[h5py.File] = None

    def _initialize(self) -> None:
        if self._datasets:
            return

        with h5py.File(self.h5_path, "r", libver="latest") as f:
            for name in self.dataset_names:
                if name not in f:
                    raise KeyError(f"Dataset '{name}' not found in file {self.h5_path}")
                data = torch.as_tensor(f[name][:], dtype=self.dtype)

                if self._length is None:
                    self._length = len(data)
                    self._all_indices = np.arange(self._length)
                elif len(data) != self._length:
                    raise ValueError("Mismatch in dataset lengths.")

                self._datasets[name] = data

        if self.indices is not None:
            self._all_indices = np.asarray(self.indices)
            self._length = len(self._all_indices)

    def __len__(self) -> int:
        self._initialize()
        return self._length  # type: ignore

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        self._initialize()
        real_idx = self._all_indices[idx]  # type: ignore
        return tuple(self._datasets[name][real_idx] for name in self.dataset_names)

    def __del__(self):
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass

