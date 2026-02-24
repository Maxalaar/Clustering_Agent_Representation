import torch
import torch.nn as nn
import math
from contextlib import contextmanager

# ————————————————————————————————————————————————————————————
#  Context manager to disable gradient tracking
# ————————————————————————————————————————————————————————————
@contextmanager
def no_grad():
    was_training = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    try:
        yield
    finally:
        torch.set_grad_enabled(was_training)

# ————————————————————————————————————————————————————————————
#  Create a fresh-initialized tensor like the given parameter
# ————————————————————————————————————————————————————————————
def create_fresh_weights_like(param, fan_mode="fan_in"):
    """Returns a tensor with the same shape and initialization strategy as the original parameter."""
    fresh = torch.empty_like(param)
    if param.dim() > 1:  # Weights (e.g., Linear, Conv)
        nn.init.kaiming_uniform_(fresh, a=math.sqrt(5), mode=fan_mode)
    else:  # Biases (1D)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(torch.empty_like(param.unsqueeze(0)))
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(fresh, -bound, bound)
    return fresh

# ————————————————————————————————————————————————————————————
#  Convex Soft Reinitialization
# ————————————————————————————————————————————————————————————
def convex_soft_weight_reinitialisation(
    module: nn.Module,
    alpha: float = 0.8,
    *,
    reset_bias: bool = False,
    only_last_block: bool = False
) -> None:
    """
    Applies a convex soft reinitialization to the parameters of a module:
    θ ← α·θ + (1−α)·ϕ, where ϕ is a freshly sampled parameter.

    Args
    ----
    module : nn.Module
        The module whose parameters to reinitialize.
    alpha : float
        Weight of the existing parameters in the convex combination (0 < alpha < 1).
    reset_bias : bool
        Whether to also reinitialize biases.
    only_last_block : bool
        If True and the module has submodules like 'layer4' (e.g., ResNet), only apply to the last block.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    with no_grad():
        for name, submodule in module.named_modules():
            # Skip earlier blocks if only_last_block is True
            if only_last_block and hasattr(module, 'layer4') and not name.startswith('layer4'):
                continue

            for param_name, param in submodule.named_parameters(recurse=False):
                if param is None:
                    continue
                if not reset_bias and "bias" in param_name:
                    continue

                fresh = create_fresh_weights_like(param)
                param.mul_(alpha).add_(fresh, alpha=(1.0 - alpha))

# ————————————————————————————————————————————————————————————
#  Example usage
# ————————————————————————————————————————————————————————————
if __name__ == "__main__":
    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )
    print("Before:", model[0].weight.norm())
    convex_soft_weight_reinitialisation(model, alpha=0.8)
    print("After :", model[0].weight.norm())
