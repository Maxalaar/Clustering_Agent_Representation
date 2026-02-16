from python_environment.utilities import install_command

if __name__ == '__main__':
    # List of commands to run
    commands = [
        'pip install "ray[data_for_clustering_function,train,tune,serve]"==2.39.0',
        'pip install dm_tree',
        'pip install lz4',
        # 'pip install tensorflow[and-cuda]',
        # 'pip install tensorflow',
        'pip install tensorboard',
        'pip install pygame',
        'pip install GPUtil',
        'pip install moviepy',
        'pip install ffmpeg',
        'pip install swig',
        'pip install h5py',
        'pip install filelock',
        'pip install lightning',
        # 'pip install --extra-index-url=https://pypi.nvidia.com "cudf-cu12==24.10.*" "dask-cudf-cu12==24.10.*" "cuml-cu12==24.10.*" "cugraph-cu12==24.10.*" "nx-cugraph-cu12==24.10.*" "cuspatial-cu12==24.10.*" "cuproj-cu12==24.10.*" "cuxfilter-cu12==24.10.*" "cucim-cu12==24.10.*" "pylibraft-cu12==24.10.*" "raft-dask-cu12==24.10.*" "cuvs-cu12==24.10.*" "nx-cugraph-cu12==24.10.*"',
        'pip install --extra-index-url=https://pypi.nvidia.com "cudf-cu12==25.6.*" "dask-cudf-cu12==25.6.*" "cuml-cu12==25.6.*" "cugraph-cu12==25.6.*" "nx-cugraph-cu12==25.6.*" "cuxfilter-cu12==25.6.*" "cucim-cu12==25.6.*" "pylibraft-cu12==25.6.*" "raft-dask-cu12==25.6.*" "cuvs-cu12==25.6.*" "nx-cugraph-cu12==25.6.*"',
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
        'conda install -y ffmpeg',
        'pip install torchvision',
        # or pip install torchvision --index-url https://download.pytorch.org/whl/cu126
        'pip install transformers',
        'pip install accelerate',
        'pip install -U vllm',
        'pip install qwen-vl-utils==0.0.14',
        'pip install torch-c-dlpack-ext',
        'pip install torchcodec',
        'pip install qwen-omni-utils',

        # 'pip install minihack',

        # 'conda install -c conda-forge pyopengl',
        # 'conda install -c conda-forge glew',
        # 'conda install -c conda-forge libstdcxx-ng',
    ]

    # Execute conda commands
    for command in commands:
        install_command(command)
