import argparse
from pathlib import Path
from typing import List

import numpy as np
from ray.rllib.core.rl_module import RLModuleSpec

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from environments.register_environments import register_environments
from rllib_repertory.architectures.lightning import Lightning
from rllib_repertory.find_best_checkpoint_path import find_best_reinforcement_learning_checkpoint_path
from rllib_repertory.get_checkpoint_algorithm_configuration import get_checkpoint_algorithm_configuration
from utilities.initialize_ray import initialize_ray
from utilities.save.get_configuration_class import get_configuration_class
from utilities.process_surrogate_policy_checkpoint_paths import process_surrogate_policy_checkpoint_paths
from utilities.save.save_dictionary import save_dictionary


def evaluation_surrogate_policy(
        experimentation_configuration: ExperimentationConfiguration,
        reinforcement_learning_path: Path,
        surrogate_policy_directory: Path,
):
    initialize_ray(experimentation_configuration)
    register_environments()

    surrogate_policy_checkpoint_paths: List[Path] = process_surrogate_policy_checkpoint_paths(surrogate_policy_directory)

    metric = experimentation_configuration.reinforcement_learning_configuration.checkpoint_score_attribute
    mode = experimentation_configuration.reinforcement_learning_configuration.checkpoint_score_order
    best_checkpoints_path: Path = find_best_reinforcement_learning_checkpoint_path(metric, mode, reinforcement_learning_path)
    algorithm_configuration = get_checkpoint_algorithm_configuration(best_checkpoints_path)

    algorithm_configuration.learners(
        num_learners=0,
        num_gpus_per_learner=0,
        num_cpus_per_learner=1,
    )

    algorithm_configuration.env_runners(
        num_env_runners=0,
        num_gpus_per_env_runner=experimentation_configuration.surrogate_policy_evaluation_configuration.number_gpus_per_environment_runners,
        num_cpus_per_env_runner=experimentation_configuration.surrogate_policy_evaluation_configuration.number_cpus_per_environment_runners,
    )

    algorithm_configuration.evaluation(
        evaluation_num_env_runners=experimentation_configuration.surrogate_policy_evaluation_configuration.number_environment_runners,
        evaluation_duration=experimentation_configuration.surrogate_policy_evaluation_configuration.evaluation_duration,
        evaluation_duration_unit='episodes',
        evaluation_sample_timeout_s=np.inf,
    )

    algorithm = algorithm_configuration.build()
    algorithm.restore(str(best_checkpoints_path))
    original_policy_evaluation_information = algorithm.evaluate()
    original_policy_return_mean = original_policy_evaluation_information['env_runners']['episode_return_mean']
    del algorithm

    surrogate_policy_return_means = []
    for surrogate_policy_checkpoint_path in surrogate_policy_checkpoint_paths:
        algorithm_configuration.rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=Lightning,
                model_config={
                    'checkpoint_path': surrogate_policy_checkpoint_path,
                },
            ),
        )
        algorithm = algorithm_configuration.build()
        surrogate_policy_evaluation_information = algorithm.evaluate()
        del algorithm
        surrogate_policy_return_means.append(surrogate_policy_evaluation_information['env_runners']['episode_return_mean'])

    surrogate_policies_reward_mean = np.array(surrogate_policy_return_means).mean()
    surrogate_policies_ratio_mean = surrogate_policies_reward_mean / original_policy_return_mean
    surrogate_policies_ratio_means = np.array(surrogate_policy_return_means) / original_policy_return_mean
    surrogate_policies_standard_deviation = surrogate_policies_ratio_means.std()

    def print_and_store_info(title, value, info_dict, key):
        print(f"{title}: {value}")
        info_dict[key] = value

    information = {}

    print_and_store_info(
        'Surrogate policies ratio mean',
        surrogate_policies_ratio_mean,
        information,
        'surrogate_policies_ratio_mean'
    )
    print_and_store_info(
        'Number of episode',
        experimentation_configuration.surrogate_policy_evaluation_configuration.evaluation_duration,
        information,
        'number_episode'
    )
    print_and_store_info(
        'Original policies reward mean',
        original_policy_return_mean,
        information,
        'original_policies_return_mean'
    )
    print_and_store_info(
        'Surrogate policies reward mean',
        surrogate_policies_reward_mean,
        information,
        'surrogate_policies_return_mean'
    )
    print_and_store_info(
        'Surrogate policies reward means',
        surrogate_policy_return_means,
        information,
        'surrogate_policies_return_means'
    )
    print_and_store_info(
        'Surrogate policies ratio means',
        surrogate_policies_ratio_means.tolist(),
        information,
        'surrogate_policies_ratio_means'
    )
    print_and_store_info(
        'Surrogate policies standard deviation',
        surrogate_policies_standard_deviation,
        information,
        'surrogate_policies_standard_deviation'
    )

    save_dictionary(
        dictionary=information,
        name='evaluation_surrogate_policy_information',
        path=experimentation_configuration.surrogate_policy_evaluation_storage_path / surrogate_policy_directory.parts[-1],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate surrogate policy.')
    parser.add_argument(
        '--experimentation_configuration_file',
        type=str,
        help="The path of the experimentation configuration file (e.g., './configurations/experimentation/cartpole.py')"
    )

    parser.add_argument(
        '--reinforcement_learning_path',
        type=str,
        help="The path of repository with the reinforcement learning checkpoint (e.g., './experiments/cartpole/reinforcement_learning/base')"
    )

    parser.add_argument(
        '--surrogate_policy_directory',
        type=str,
        nargs='+',
        help="One or more directories path containing .ckpt files of the surrogate policy."
    )

    arguments = parser.parse_args()
    configuration_class = get_configuration_class(arguments.experimentation_configuration_file)

    reinforcement_learning_path = Path(arguments.reinforcement_learning_path)
    if not reinforcement_learning_path.is_absolute():
        reinforcement_learning_path = Path.cwd() / reinforcement_learning_path

    for path in arguments.surrogate_policy_directory:
        evaluation_surrogate_policy(configuration_class, reinforcement_learning_path, Path(path))





