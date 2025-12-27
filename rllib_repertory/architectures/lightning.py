from pathlib import Path

import torch

from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from ray.rllib.utils.annotations import override
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.core.columns import Columns

from lightning_repertory.load_surrogate_policy import load_surrogate_policy


class Lightning(TorchRLModule):
    @override(TorchRLModule)
    def setup(self):
        self.checkpoint_path: Path = self.model_config.get('checkpoint_path')
        self.lightning_module: BaseSurrogatePolicy = load_surrogate_policy(self.checkpoint_path)
        self.lightning_module = self.lightning_module.eval()


    @override(TorchRLModule)
    def _forward(self, batch, **kwargs):
        with torch.no_grad():
            action_distribution_inputs = self.lightning_module(batch[Columns.OBS])
        return {
            Columns.ACTION_DIST_INPUTS: action_distribution_inputs,
        }
