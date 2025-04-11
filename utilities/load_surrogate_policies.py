from typing import List, Dict
from pathlib import Path

from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from utilities.load_surrogate_policies_configuration import load_surrogate_policies_configuration


def load_surrogate_policies(surrogate_policy_checkpoint_paths: List[Path]) -> List[BaseSurrogatePolicy]:
    surrogate_policies = []

    for surrogate_policy_checkpoint_path in surrogate_policy_checkpoint_paths:
        surrogate_policy_training_configuration: Dict = load_surrogate_policies_configuration(surrogate_policy_checkpoint_path)
        surrogate_policy: BaseSurrogatePolicy = surrogate_policy_training_configuration['architecture_type'].load_from_checkpoint(surrogate_policy_checkpoint_path)
        surrogate_policy.eval()
        surrogate_policies.append(surrogate_policy)

    return surrogate_policies