# Conda Environment Setup

To set up the required environment for this project, follow these steps:

1. **Create a Conda Environment:**
```bash
conda create --name Clustering_Agent_Latent_Space python=3.12
```

2. **Activate the Environment**:
```bash
conda activate Clustering_Agent_Latent_Space
```

3. **Set Environment Variables:**

Move to project directory :

```bash
cd .../Clustering_Agent_Latent_Space
```

After activating the environment, set the PYTHONPATH variable to the current directory:
```bash
conda env config vars set PYTHONPATH='.'
conda activate
conda activate Clustering_Agent_Latent_Space
```

4. **Packages:**

Restore packages (best option) :
```bash
cd ./python_environment/
python ./restore.py
```

Or install packages:
```bash
python ./python_environment/install.py
```

# Ray RLlib Optimizer-Restore Patch (required for resuming training)

> **Not needed with Ray 2.59.** The bug is fixed upstream there (`TorchLearner._set_optimizer_state`
> no longer converts the optimizer's `param_groups` to tensors), so you can skip this section.

Resuming a PPO training run from a checkpoint (`continue_reinforcement_learning_training.py`) can crash with:
```
ValueError: beta1 as a Tensor is not supported for capturable=False and foreach=True
```
This is a Ray RLlib bug: restoring a checkpointed optimizer's state turns Adam's scalar
hyperparameters (`betas`, `lr`, `eps`) into 0-dim tensors instead of plain Python floats,
which recent torch versions reject on GPU. This has nothing to do with our own code or
configuration — it's a bug inside Ray itself.

**Install the fix (once per conda environment / once per machine):**
```bash
cat > "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/sitecustomize.py" << 'EOF'
import sys

_PROJECT_ROOT = '/media/SSD_1To/Programing_Projects/Python/Clustering_Agent_Latent_Space'

if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from rllib_repertory.patch_torch_learner_optimizer_state_restore import install as _install_rllib_optimizer_restore_patch
    _install_rllib_optimizer_restore_patch()
except Exception as _rllib_optimizer_restore_patch_error:
    sys.stderr.write(
        f'[sitecustomize] Could not install RLlib optimizer-restore patch: {_rllib_optimizer_restore_patch_error!r}\n'
    )
EOF
```
(Adjust `_PROJECT_ROOT` inside the heredoc first if the project lives at a different path
on that machine.)

**How it works, in short:** Python automatically runs a file called `sitecustomize.py` — if
present — every time it starts, in every script, including every Ray worker process. The
snippet above installs one at the root of this conda environment's `site-packages`, which
loads the actual fix from
[rllib_repertory/patch_torch_learner_optimizer_state_restore.py](rllib_repertory/patch_torch_learner_optimizer_state_restore.py).
That file does *not* edit Ray's installed code — it registers an import hook that waits for
Ray's `torch_learner` module to load, then patches the one faulty method in memory, in every
process. Because the fix lives outside the `ray` package, `pip install --upgrade ray` never
touches or removes it.

**What this means for updates:**
- You can run `pip install --upgrade ray` (or update torch) inside this same conda
  environment as often as you want — the patch keeps applying itself automatically.
- If you ever recreate the conda environment from scratch, or set this project up on a
  new machine, you need to re-run the command above once in that new environment (it's not
  part of the project's own files, it lives in the conda environment).
- If a future Ray release renames or removes the `TorchLearner` class or its
  `_set_optimizer_state` method (an internal, undocumented API), the patch would silently
  stop applying — resuming training would either work fine (if Ray fixed the bug itself) or
  the original crash could come back. If the crash reappears after a Ray upgrade, this is the
  first place to check.

# Cubeball Environment

The `cubeball` package is not on PyPI (so it is not in `configuration.yml`): install it from its repository.
It expects the exported Godot game in `cubeball_godot/` next to the package:
```bash
git clone https://github.com/Maxalaar/Cubeball_Environment.git
pip install -e ./Cubeball_Environment
ln -s <path_to_Cubeball_godot_project>/builds/linux ./Cubeball_Environment/cubeball_godot
```

# Set Weights and Biases API Key
```bash
mkdir -p ./secrets && echo 'your_wandb_api_key' > ./secrets/wandb_api_key.txt
```

# Remove Conda Environment

```bash
conda remove -n Clustering_Agent_Latent_Space --all
```

# GPU

Find the best available version of CUDA on your computer :
```bash
nvidia-smi
```

Find the version of CUDA currently installed
```bash
nvcc --version
```

# Explainability Pipeline

1. Reinforcement Learning Training
```bash
python3 ./executables/reinforcement_learning_training.py \
  --experimentation_configuration_file configurations/experimentation/<name_of_configuration_file.py>
```

2. Video Generation
```bash
python3 ./executables/video_episodes_generation.py \
  --experimentation_configuration_file ./configurations/experimentation/<name_of_configuration_file.py> \
  --reinforcement_learning_path experiments/<path_to_reinforcement_learning_save_directory>
```

3. Generation trajectory dataset
```bash
python3 ./executables/trajectory_dataset_generation.py \
  --experimentation_configuration_file ./configurations/experimentation/<name_of_configuration_file.py> \
  --reinforcement_learning_path experiments/<path_to_reinforcement_learning_save_directory>
```

4. Training surrogate policy
```bash
python3 ./executables/surrogate_policy_training.py \
  --experimentation_configuration_file ./configurations/experimentation/<name_of_configuration_file.py> \
  --trajectory_dataset_path ./experiments/<path_to_trajectory_dataset>
```

Or if you want to continue the training :
```bash
python3 ./executables/surrogate_policy_training.py \
  --experimentation_configuration_file ./configurations/experimentation/<name_of_configuration_file.py> \
  --trajectory_dataset_path ./experiments/<path_to_trajectory_dataset> \
  --surrogate_policy_checkpoint_path experiments/<path_to_surrogate_policy_checkpoint>.ckpt
```

5. Evaluation surrogate policy
```bash
python3 ./executables/surrogate_policy_evaluation.py \
  --experimentation_configuration_file ./configurations/experimentation/<name_of_configuration_file.py> \
  --reinforcement_learning_path experiments/<path_to_reinforcement_learning_save_directory> \
  --surrogate_policy_directory experiments/<path_to_surrogate_policy_checkpoint>.ckpt
```

6. Analyse of the latent space
```bash
python3 ./executables/latent_space_analysis.py \
  --experimentation_configuration_file ./configurations/experimentation/<name_of_configuration_file.py> \
  --trajectory_dataset_path ./experiments/<path_to_trajectory_dataset> \
  --surrogate_policy_directory experiments/<path_to_surrogate_policy_checkpoint>.ckpt
```