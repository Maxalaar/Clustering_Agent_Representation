import argparse
from pathlib import Path
from typing import Optional, List

import pytorch_lightning as pl
import ray
from ray.rllib.evaluation.rollout_worker import torch

from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from lightning_repertory.h5_data_module import H5DataModule
from utilities.display_h5_file_information import display_h5_file_information
from utilities.get_configuration_class import get_configuration_class
from utilities.process_surrogate_policy_checkpoint_paths import process_surrogate_policy_checkpoint_paths


def surrogate_policy_training(
        experimentation_configuration: ExperimentationConfiguration,
        trajectory_dataset_path: Path,
        surrogate_policy_checkpoint_path: Optional[Path] = None,
):
    trajectory_dataset_file_path = trajectory_dataset_path / 'trajectory_dataset.h5'
    display_h5_file_information(trajectory_dataset_file_path)

    torch.set_float32_matmul_precision('medium')

    if not isinstance(experimentation_configuration.surrogate_policy_training_configuration, list):
        experimentation_configuration.surrogate_policy_training_configuration = [experimentation_configuration.surrogate_policy_training_configuration]

    for surrogate_policy_training_configuration in experimentation_configuration.surrogate_policy_training_configuration:
        surrogate_policy_training_configuration: SurrogatePolicyTrainingConfiguration
        data_module = H5DataModule(
            h5_path=trajectory_dataset_file_path,
            dataset_names=['observations', 'action_distribution_inputs'],
            batch_size=surrogate_policy_training_configuration.batch_size,
            num_workers=surrogate_policy_training_configuration.data_loader_number_workers,
            block_size=surrogate_policy_training_configuration.data_loader_block_size,
            max_blocks_in_memory=surrogate_policy_training_configuration.data_loader_max_blocks_in_memory,
        )

        data_module.setup()

        surrogate_policy_checkpoint_paths: List[Path] = [None] * surrogate_policy_training_configuration.number_surrogate_policies_to_train
        if surrogate_policy_checkpoint_path is not None:
            surrogate_policy_checkpoint_paths: List[Path] = process_surrogate_policy_checkpoint_paths(surrogate_policy_checkpoint_path)
            if len(surrogate_policy_checkpoint_paths) < surrogate_policy_training_configuration.number_surrogate_policies_to_train:
                raise ValueError('')

        # Dans la boucle for policy_id...
        for policy_id in range(surrogate_policy_training_configuration.number_surrogate_policies_to_train):
            print(
                f"Starting training of surrogate policy {policy_id + 1}/{surrogate_policy_training_configuration.number_surrogate_policies_to_train}")

            surrogate_policy = surrogate_policy_training_configuration.architecture_type(
                input_shape=data_module.shapes['observations'],
                output_shape=data_module.shapes['action_distribution_inputs'],
                data_module=data_module,
                learning_rate=surrogate_policy_training_configuration.learning_rate,
                clustering_module=surrogate_policy_training_configuration.clustering_module,
                clustering_module_configuration=surrogate_policy_training_configuration.clustering_module_configuration,
                **surrogate_policy_training_configuration.architecture_configuration,
                action_loss_coefficient=surrogate_policy_training_configuration.action_loss_coefficient,
                clustering_loss_coefficient=surrogate_policy_training_configuration.clustering_loss_coefficient,
            )

            if surrogate_policy_checkpoint_paths[policy_id] is not None:
                checkpoint = torch.load(surrogate_policy_checkpoint_paths[policy_id], weights_only=False)
                surrogate_policy.load_state_dict(checkpoint['state_dict'], strict=False)

            logger = TensorBoardLogger(
                save_dir=experimentation_configuration.surrogate_policy_storage_path,
                prefix='pytorch_lightning/',
                name=surrogate_policy_training_configuration.training_name,
            )
            surrogate_policy_training_configuration.to_yaml_file(Path(logger.log_dir))

            checkpoint_callback = ModelCheckpoint(
                train_time_interval=surrogate_policy_training_configuration.model_checkpoint_time_interval,
                save_top_k=1,
                # save_on_train_epoch_end=True,
            )

            trainer = pl.Trainer(
                max_epochs=surrogate_policy_training_configuration.maximum_training_epoch_by_policy,
                max_time=surrogate_policy_training_configuration.maximum_training_time_by_policy,
                logger=logger,
                check_val_every_n_epoch=surrogate_policy_training_configuration.evaluation_every_n_epoch,
                callbacks=[checkpoint_callback],
            )

            # Entraînement sans spécifier ckpt_path
            trainer.fit(
                model=surrogate_policy,
                train_dataloaders=data_module.train_dataloader(),
                val_dataloaders=data_module.val_dataloader(),
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train surrogate policy from trajectory dataset.')
    parser.add_argument(
        '--experimentation_configuration_file',
        type=str,
        help="The path of the experimentation configuration file (e.g., './configurations/experimentation/cartpole.py')"
    )

    parser.add_argument(
        '--trajectory_dataset_path',
        type=str,
        help="The path of trajectory dataset directory (e.g., './experiments/cartpole/datasets/base/')"
    )

    parser.add_argument(
        '--surrogate_policy_checkpoint_path',
        type=str,
        help="Optional argument that allows resuming training by specifying a checkpoint of a substitute policy (e.g., './experiments/cartpole/surrogate_policy/base/version_[...]/checkpoints/[...].ckpt')"
    )

    arguments = parser.parse_args()
    configuration_class = get_configuration_class(arguments.experimentation_configuration_file)

    trajectory_dataset_path = Path(arguments.trajectory_dataset_path)
    if not trajectory_dataset_path.is_absolute():
        trajectory_dataset_path = Path.cwd() / trajectory_dataset_path

    if arguments.surrogate_policy_checkpoint_path is not None:
        surrogate_policy_checkpoint_path = Path(arguments.surrogate_policy_checkpoint_path)
        if not surrogate_policy_checkpoint_path.is_absolute():
            surrogate_policy_checkpoint_path = Path.cwd() / surrogate_policy_checkpoint_path
    else:
        surrogate_policy_checkpoint_path = None

    surrogate_policy_training(configuration_class, trajectory_dataset_path, surrogate_policy_checkpoint_path)
