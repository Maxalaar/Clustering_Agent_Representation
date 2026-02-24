from python_environment.utilities import install_command

# Upgrade pip, setuptools, wheel first for better build compatibility
install_command('pip install --upgrade pip setuptools wheel')

pip_packages = [
    '"numpy<2"',
    'ray[train,tune,serve]==2.39.0',
    'dm_tree',
    'lz4',
    # 'tensorflow[and-cuda]',
    # 'tensorflow',
    'tensorboard',
    'pygame',
    'GPUtil',
    'moviepy',
    'ffmpeg',
    'swig',
    'h5py',
    'filelock',
    'lightning',
    # 'cudf-cu12==24.10.*', ... (RAPIDS commented out)
    'torchgmm',
    'bokeh',
    'selenium',
    'imbalanced-learn',
    'pettingzoo',
    'ale-py>=0.11.1',
    'Box2D',
    'gymnasium[mujoco]',
    'flappy-bird-gymnasium',
    'tetris-gymnasium',
    'minigrid',
    'einops',
    'pytorch-metric-learning',
    'clustpy[full]',
    'wandb',
    'vizdoom',
    'godot-rl',
    'gymnasium>=1.1.0',
    'rlgym[all]',
    # 'git+https://github.com/AechPro/rlgym-ppo',
    'torchvision',
    # or 'torchvision --index-url https://download.pytorch.org/whl/cu126',
    'transformers',
    'accelerate',
    # 'vllm',
    'qwen-vl-utils==0.0.14',
    'torch-c-dlpack-ext',
    'torchcodec',
    'qwen-omni-utils',
    # 'minihack',
]

commands = [
    'pip install "pyyaml>=6.0"',
    'pip install ' + ' '.join(pip_packages),
    # 'conda install -y ffmpeg',
    # 'conda install -c conda-forge pyopengl',
    # 'conda install -c conda-forge glew',
    # 'conda install -c conda-forge libstdcxx-ng',
]

# Execute install commands
for command in commands:
    install_command(command)
