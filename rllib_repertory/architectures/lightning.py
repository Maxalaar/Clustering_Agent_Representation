from pathlib import Path

import torch

from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from lightning_repertory.architectures.cnn_surrogate_policy import CNNSurrogatePolicy
from lightning_repertory.architectures.dense_surrogate_policy import DenseSurrogatePolicy
from ray.rllib.utils.annotations import override
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.core.columns import Columns

from utilities.load_surrogate_policies import load_surrogate_policies


class Lightning(TorchRLModule):
    @override(TorchRLModule)
    def setup(self):
        self.checkpoint_path: Path = self.model_config.get('checkpoint_path')
        self.lightning_module: BaseSurrogatePolicy = load_surrogate_policies([self.checkpoint_path])[0]

        # surrogate_policy_training_configuration = load_surrogate_policies_configuration(self.checkpoint_path)
        # self.lightning_module: BaseSurrogatePolicy = surrogate_policy_training_configuration['architecture_type'].load_from_checkpoint(self.checkpoint_path)

    @override(TorchRLModule)
    def _forward(self, batch, **kwargs):
        with torch.no_grad():
            action_distribution_inputs = self.lightning_module(batch[Columns.OBS])
        return {
            Columns.ACTION_DIST_INPUTS: action_distribution_inputs,
        }
