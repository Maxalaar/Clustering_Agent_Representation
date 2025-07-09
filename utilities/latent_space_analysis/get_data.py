from pathlib import Path
from typing import List
import torch

from lightning_repertory.h5_data_module import H5DataModule
from utilities.display_h5_file_information import display_h5_file_information


def get_data(
        dataset_names:List[str],
        data_number:int,
        trajectory_dataset_file_path: Path,
        device=torch.device('cpu'),
        batch_size=1000,
        number_workers=2,
        random_indices=True,
):
    display_h5_file_information(trajectory_dataset_file_path)
    data_module = H5DataModule(
        h5_path=trajectory_dataset_file_path,
        dataset_names=dataset_names,
        batch_size=batch_size,
        number_workers=number_workers,
    )
    data_module.setup()
    data = data_module.load_data(number_datas=data_number, device=device, random_indices=random_indices)
    return data