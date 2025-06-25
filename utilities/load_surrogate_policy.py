from typing import List, Dict, Union
from pathlib import Path
from configurations.structure.surrogate_policy_training_configuration import SurrogatePolicyTrainingConfiguration
from lightning_repertory.architectures.base_surrogate_policy import BaseSurrogatePolicy
from utilities.load_surrogate_policies_configuration import load_surrogate_policies_configuration

def load_surrogate_policy(
    surrogate_policy_checkpoint_path: Union[List[Path], Path]
) -> Union[List[BaseSurrogatePolicy], BaseSurrogatePolicy]:
    if isinstance(surrogate_policy_checkpoint_path, list):
        surrogate_policies = []
        for checkpoint_path in surrogate_policy_checkpoint_path:
            surrogate_policy_training_configuration: Dict = load_surrogate_policies_configuration(checkpoint_path)
            surrogate_policy: BaseSurrogatePolicy = surrogate_policy_training_configuration['architecture_type'].load_from_checkpoint(checkpoint_path)
            surrogate_policy.eval()
            surrogate_policies.append(surrogate_policy)
        return surrogate_policies
    elif isinstance(surrogate_policy_checkpoint_path, Path):
        surrogate_policy_training_configuration: Dict = load_surrogate_policies_configuration(surrogate_policy_checkpoint_path)
        surrogate_policy: BaseSurrogatePolicy = surrogate_policy_training_configuration['architecture_type'].load_from_checkpoint(surrogate_policy_checkpoint_path)
        surrogate_policy.eval()
        return surrogate_policy
    else:
        raise ValueError("surrogate_policy_checkpoint_path must be either a Path or a List of Paths")
