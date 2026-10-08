from python_environment.utilities import install_command

if __name__ == '__main__':
    # List of commands to run
    commands = [
        'pip install --extra-index-url=https://pypi.nvidia.com "cudf-cu12==26.2.*" "dask-cudf-cu12==26.2.*" "cuml-cu12==26.2.*" "cugraph-cu12==26.2.*" "nx-cugraph-cu12==26.2.*" "cuxfilter-cu12==26.2.*" "cucim-cu12==26.2.*" "pylibraft-cu12==26.2.*" "raft-dask-cu12==26.2.*" "cuvs-cu12==26.2.*"',
        'pip install "ray[data_for_clustering_function,train,tune,serve]"==2.54.0',
        'pip install dm_tree',
        'pip install lz4',
        'pip install tensorboard',
        'pip install GPUtil',
        'pip install moviepy',
        'pip install swig',
        'pip install h5py',
        'pip install filelock',
        'pip install lightning',
        'pip install torchgmm',
        'pip install bokeh',
        'pip install selenium',
        'pip install einops',
        'pip install pytorch-metric-learning',
        'pip install clustpy[full]',
        'pip install wandb',
        'pip install onnxscript',
        # ncnn export (rllib_repertory/export/ncnn_export.py). numpy pinned: ncnn would
        # otherwise pull the latest numpy, too recent for numba and mistral-common.
        'pip install pnnx ncnn "numpy<2.4"',

        # Environment
        'pip install pygame',
        'pip install gymnasium',
        'pip install pettingzoo',
        'pip install ale-py',
        'pip install Box2D',
        'pip install gymnasium[mujoco]',
        'pip install flappy-bird-gymnasium',
        'pip install tetris-gymnasium',
        'pip install minigrid',
        'pip install vizdoom',
        'pip install godot-rl',
        'pip install rlgym[all]',

        # LLM
        'pip install transformers',
        'pip install accelerate',
        'pip install -U vllm',
        'pip install qwen-vl-utils==0.0.14',
        'pip install torch-c-dlpack-ext',
        'pip install qwen-omni-utils',

    ]

    # Execute conda commands
    for command in commands:
        install_command(command)
