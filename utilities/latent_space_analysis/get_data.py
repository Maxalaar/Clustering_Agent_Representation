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
        number_workers=1,
        shuffle=True,
):
    display_h5_file_information(trajectory_dataset_file_path)
    data_module = H5DataModule(
        h5_path=trajectory_dataset_file_path,
        dataset_names=dataset_names,
        batch_size=None,
        num_workers=number_workers,
        block_size=data_number,
        max_blocks_in_memory=1,
    )
    data_module.setup()
    data = data_module.load_data(number_datas=data_number, device=device, shuffle=shuffle)
    del data_module
    return tuple(data.values())
