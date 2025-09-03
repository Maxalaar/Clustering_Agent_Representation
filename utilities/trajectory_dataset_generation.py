import argparse

import ray
import warnings
from pathlib import Path

from ray.rllib.algorithms import Algorithm

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from environments.register_environments import register_environments
from rllib_repertory.find_best_checkpoint_path import find_best_reinforcement_learning_checkpoint_path
from rllib_repertory.get_checkpoint_algorithm_configuration import get_checkpoint_algorithm_configuration
from rllib_repertory.save_trajectory_callback import SaveTrajectoryCallback
from utilities.display_h5_file_information import display_h5_file_information


def trajectory_dataset_generation(experimentation_configuration: ExperimentationConfiguration, reinforcement_learning_path: Path, save_rendering: bool = False):
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    ray.init(
        local_mode=experimentation_configuration.ray_local_mode,
        _temp_dir=experimentation_configuration.ray_temporary_directory,
    )

    register_environments()

    local_path = reinforcement_learning_path.relative_to(experimentation_configuration.reinforcement_learning_storage_path)
    if save_rendering:
        path_file: Path = experimentation_configuration.dataset_path / local_path / experimentation_configuration.trajectory_dataset_with_rending_generation_configuration.file_name
    else:
        path_file: Path = experimentation_configuration.dataset_path / local_path / experimentation_configuration.trajectory_dataset_generation_configuration.file_name

    def create_save_trajectory_callback():
        return SaveTrajectoryCallback(
            h5_file_path=path_file,
            save_rendering=save_rendering,
            image_compression_function=experimentation_configuration.trajectory_dataset_with_rending_generation_configuration.image_compression_function,
            image_compression_configuration=experimentation_configuration.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration,
        )

    best_checkpoints_path: Path = find_best_reinforcement_learning_checkpoint_path(reinforcement_learning_path)
    algorithm_configuration = get_checkpoint_algorithm_configuration(best_checkpoints_path)

    if save_rendering:
        algorithm_configuration.env_config.update({'render_mode': 'rgb_array'})
        trajectory_dataset_generation_configuration = experimentation_configuration.trajectory_dataset_with_rending_generation_configuration
    else:
        trajectory_dataset_generation_configuration = experimentation_configuration.trajectory_dataset_generation_configuration

    algorithm_configuration.rl_module(
        model_config=algorithm_configuration.model_config | {'recorder_mode': True}
    )
    algorithm_configuration.learners(
        num_learners=0,
        num_gpus_per_learner=0,
        num_cpus_per_learner=0,
    )
    algorithm_configuration.env_runners(
        explore=trajectory_dataset_generation_configuration.explore,
        num_env_runners=0,
        num_envs_per_env_runner=trajectory_dataset_generation_configuration.number_environment_per_environment_runners,
        num_cpus_per_env_runner=trajectory_dataset_generation_configuration.number_cpus_per_environment_runners,
        num_gpus_per_env_runner=trajectory_dataset_generation_configuration.number_gpus_per_environment_runners,
    )
    algorithm_configuration.evaluation(
        evaluation_num_env_runners=trajectory_dataset_generation_configuration.number_environment_runners,
        evaluation_duration_unit='timesteps',
        evaluation_duration=trajectory_dataset_generation_configuration.minimal_steps_per_iteration_per_environment_runners,
    )

    algorithm_configuration.callbacks(create_save_trajectory_callback)
    algorithm: Algorithm = algorithm_configuration.build()

    algorithm.restore(str(best_checkpoints_path))

    for i in range(trajectory_dataset_generation_configuration.number_iterations):
        algorithm.evaluate()
        print('iteration: ' + str(i))

    display_h5_file_information(path_file)