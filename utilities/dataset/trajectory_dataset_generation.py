import warnings
from pathlib import Path

from ray.rllib.algorithms import Algorithm

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from environments.register_environments import register_environments
from rllib_repertory.find_best_checkpoint_path import find_best_reinforcement_learning_checkpoint_path
from rllib_repertory.get_checkpoint_algorithm_configuration import get_checkpoint_algorithm_configuration
from rllib_repertory.save_trajectory_callback import SaveTrajectoryCallback
from utilities.dataset.delete_invalid_parquet import delete_invalid_parquet
from utilities.dataset.summarize_parquet_directory import summarize_parquet_directory
from utilities.initialize_ray import initialize_ray


def trajectory_dataset_generation(experimentation_configuration: ExperimentationConfiguration, reinforcement_learning_path: Path, save_rendering: bool = False):
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    initialize_ray(experimentation_configuration)

    register_environments()

    local_path = reinforcement_learning_path.relative_to(experimentation_configuration.reinforcement_learning_storage_path)
    if save_rendering:
        directory_path: Path = experimentation_configuration.dataset_path / local_path / experimentation_configuration.trajectory_dataset_with_rending_generation_configuration.directory_name
    else:
        directory_path: Path = experimentation_configuration.dataset_path / local_path / experimentation_configuration.trajectory_dataset_generation_configuration.directory_name

    def create_save_trajectory_callback():
        return SaveTrajectoryCallback(
            directory_path=directory_path,
            save_rendering=save_rendering,
            image_compression_function=experimentation_configuration.trajectory_dataset_with_rending_generation_configuration.image_compression_function,
            image_compression_configuration=experimentation_configuration.trajectory_dataset_with_rending_generation_configuration.image_compression_configuration,
        )

    metric = experimentation_configuration.reinforcement_learning_configuration.checkpoint_score_attribute
    mode = experimentation_configuration.reinforcement_learning_configuration.checkpoint_score_order
    best_checkpoints_path: Path = find_best_reinforcement_learning_checkpoint_path(metric, mode, reinforcement_learning_path)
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
        evaluation_duration_unit=trajectory_dataset_generation_configuration.duration_unit,
        evaluation_duration=trajectory_dataset_generation_configuration.duration_per_iteration,
        evaluation_sample_timeout_s=trajectory_dataset_generation_configuration.evaluation_sample_timeout_s,
    )

    algorithm_configuration.callbacks(create_save_trajectory_callback)
    algorithm: Algorithm = algorithm_configuration.build()

    algorithm.restore(str(best_checkpoints_path))

    for i in range(trajectory_dataset_generation_configuration.number_iterations):
        print('start iteration: ' + str(i+1))
        algorithm.evaluate()

    delete_invalid_parquet(directory_path)
    summarize_parquet_directory(directory_path)