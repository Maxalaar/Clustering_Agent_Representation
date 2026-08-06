from ray.rllib.utils.from_config import NotProvided

from configurations.structure.trajectory_dataset_generation_configuration import \
    TrajectoryDatasetGenerationConfiguration
from utilities.image_compression import image_compression


class TrajectoryDatasetWithRenderingGenerationConfiguration(TrajectoryDatasetGenerationConfiguration):
    def __init__(self):
        super().__init__()
        self.directory_name: str = 'trajectory_with_rendering'
        self.file_name: str = 'trajectory_dataset_with_rendering.h5'

        self.image_compression_function = image_compression
        self.image_compression_configuration = {
            'new_width': 400,
            'new_height': 400,
        }
