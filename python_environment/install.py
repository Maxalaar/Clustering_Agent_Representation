from python_environment.utilities import install_command

if __name__ == '__main__':
    # List of commands to run
    commands = [
        'pip install --extra-index-url=https://pypi.nvidia.com "cudf-cu12==26.2.*" "dask-cudf-cu12==26.2.*" "cuml-cu12==26.2.*" "cugraph-cu12==26.2.*" "nx-cugraph-cu12==26.2.*" "cuxfilter-cu12==26.2.*" "cucim-cu12==26.2.*" "pylibraft-cu12==26.2.*" "raft-dask-cu12==26.2.*" "cuvs-cu12==26.2.*"',
        'pip install "ray[data_for_clustering_function,train,tune,serve]"==2.39.0',
        'pip install dm_tree',
        'pip install lz4',
        'pip install tensorboard',
        'pip install pygame',
        'pip install GPUtil',
        'pip install moviepy',
        'pip install swig',
        'pip install h5py',
        'pip install filelock',
        'pip install lightning',
        'pip install torchgmm',
        'pip install bokeh',
        'pip install selenium',
        'pip install imbalanced-learn',
        'pip install pettingzoo',
        'pip install "ale-py>=0.11.1"',
        'pip install Box2D',
        'pip install gymnasium[mujoco]',
        'pip install flappy-bird-gymnasium',
        'pip install tetris-gymnasium',
        'pip install minigrid',
        'pip install einops',
        'pip install pytorch-metric-learning',
        'pip install clustpy[full]',
        'pip install wandb',
        'pip install vizdoom',
        'pip install godot-rl',
        'pip install "gymnasium>=1.1.0"',
        'pip install rlgym[all]',
        # 'pip install git+https://github.com/AechPro/rlgym-ppo',

        # LLM
        'pip install transformers',
        'pip install accelerate',
        'pip install -U vllm',
        'pip install qwen-vl-utils==0.0.14',
        'pip install torch-c-dlpack-ext',
        'pip install qwen-omni-utils',

        # 'pip install minihack',

        # 'conda install -c conda-forge pyopengl',
        # 'conda install -c conda-forge glew',
        # 'conda install -c conda-forge libstdcxx-ng',
    ]

    # Execute conda commands
    for command in commands:
        install_command(command)
