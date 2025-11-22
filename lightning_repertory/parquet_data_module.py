from pathlib import Path
from typing import Optional, List

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from lightning_repertory.parquet_iterable_dataset import ParquetIterableDataset


class TrackingDataLoader(DataLoader):
    """
    Custom DataLoader that provides iteration tracking for PyTorch Lightning.
    This enables the progress bar to show iterations per second (it/s) and
    properly calculate the number of batches per epoch.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Store dataset length if available
        self._dataset_length = len(self.dataset) if hasattr(self.dataset, '__len__') else None

    def __iter__(self):
        """Standard iteration - enables progress bar tracking"""
        return super().__iter__()

    def __len__(self):
        """
        Return the number of batches per epoch.
        This is essential for PyTorch Lightning's progress bar.

        Returns:
            Number of batches, or 0 if dataset length is unknown
        """
        if self._dataset_length is None:
            # For true IterableDatasets without __len__, we can't determine length
            # PyTorch Lightning will use a default or show unknown progress
            return 0

        if self.batch_size is None:
            return self._dataset_length

        # Calculate number of batches (round up for partial batches)
        return (self._dataset_length + self.batch_size - 1) // self.batch_size


class ParquetDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for Parquet datasets with progress tracking.
    Handles train/validation splits and creates optimized DataLoaders.
    """

    def __init__(
            self,
            dataset_directory: Path,
            batch_size: int = 32,
            num_workers: int = 0,
            prefetch_factor: int = 2,
            train_ratio: float = 0.8,
            val_ratio: float = 0.2,
            column_names: Optional[List[str]] = None,
            shuffle_train: bool = True,
            chunk_size: int = 10000,
    ):
        """
        Initialize the DataModule.

        Args:
            dataset_directory: Path to directory containing .parquet files
            batch_size: Number of samples per batch
            num_workers: Number of worker processes for data loading
            prefetch_factor: Number of batches to prefetch per worker
            train_ratio: Proportion of data for training (0.0 to 1.0)
            val_ratio: Proportion of data for validation (0.0 to 1.0)
            column_names: Optional list of columns to load. If None, loads all
            shuffle_train: Whether to shuffle training data
            chunk_size: Number of rows per chunk for load balancing
        """
        super().__init__()
        self.dataset_directory = Path(dataset_directory)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.column_names = column_names
        self.shuffle_train = shuffle_train
        self.chunk_size = chunk_size

        # Validate that train and validation ratios sum to 1.0
        if abs(train_ratio + val_ratio - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio must equal 1.0")

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

        # Will be initialized in setup()
        self.train_dataset = None
        self.val_dataset = None
        self.train_total_samples = 0
        self.val_total_samples = 0

        # Save hyperparameters for logging (exclude path for security)
        self.save_hyperparameters(ignore=['dataset_directory'])

    def setup(self, stage: Optional[str] = None) -> None:
        """
        Setup datasets for training and validation.
        Called automatically by PyTorch Lightning before training begins.

        Args:
            stage: Current stage ('fit', 'validate', 'test', or None)
        """
        if stage == "fit" or stage is None:
            # Create a temporary dataset to get total sample count
            temp_dataset = ParquetIterableDataset(
                dataset_directory=self.dataset_directory,
                column_names=self.column_names,
                shuffle=False,
                chunk_size=self.chunk_size,
            )

            # Calculate train/val split sizes
            total_samples = len(temp_dataset)
            train_size = int(total_samples * self.train_ratio)
            val_size = total_samples - train_size

            # Create training dataset
            self.train_dataset = ParquetIterableDataset(
                dataset_directory=self.dataset_directory,
                column_names=self.column_names,
                shuffle=self.shuffle_train,
                chunk_size=self.chunk_size,
            )
            self.train_total_samples = train_size

            # Create validation dataset (no shuffling for reproducibility)
            self.val_dataset = ParquetIterableDataset(
                dataset_directory=self.dataset_directory,
                column_names=self.column_names,
                shuffle=False,
                chunk_size=self.chunk_size,
            )
            self.val_total_samples = val_size

            print(f"Data split: {self.train_total_samples} training samples, "
                  f"{self.val_total_samples} validation samples")

    def train_dataloader(self) -> DataLoader:
        """
        Create the training DataLoader.

        Returns:
            Configured DataLoader for training
        """
        if self.train_dataset is None:
            raise RuntimeError("Call setup() before accessing dataloaders")

        return TrackingDataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            # Only use prefetch_factor if we have workers
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            # Keep workers alive between epochs for efficiency
            persistent_workers=self.num_workers > 0,
            # Pin memory for faster GPU transfer
            pin_memory=True
        )

    def val_dataloader(self) -> DataLoader:
        """
        Create the validation DataLoader.

        Returns:
            Configured DataLoader for validation
        """
        if self.val_dataset is None:
            raise RuntimeError("Call setup() before accessing dataloaders")

        return TrackingDataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            persistent_workers=self.num_workers > 0,
            pin_memory=True
        )

    def test_dataloader(self) -> DataLoader:
        """
        Create the test DataLoader (uses validation dataset by default).

        Returns:
            Configured DataLoader for testing
        """
        return self.val_dataloader()