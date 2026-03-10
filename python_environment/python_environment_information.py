import sys
import os

# Try importing optional libraries safely
try:
    import ray
    ray_available = True
except ImportError:
    ray_available = False
    print("Ray is not installed. Ray-related information will be skipped.\n")

try:
    import torch
    torch_available = True
except ImportError:
    torch_available = False
    print("PyTorch is not installed. Torch-related information will be skipped.\n")


def environment_information():
    # Display the current Conda environment
    conda_env = os.getenv('CONDA_DEFAULT_ENV')
    if conda_env:
        print('Conda environment name:', conda_env)
    else:
        print('You are not in a Conda environment.')
    print()

    # Display Python version
    print('Python version:', sys.version)

    # Ray version
    if ray_available:
        print('Ray version:', ray.__version__)
    else:
        print('Ray version: Not available (Ray not installed)')

    # PyTorch version
    if torch_available:
        print('PyTorch version:', torch.__version__)
    else:
        print('PyTorch version: Not available (PyTorch not installed)')

    print()

    # CUDA / Torch info
    if torch_available:
        cuda_available = torch.cuda.is_available()
        print(f'Is CUDA available? {cuda_available}')

        device = torch.device('cuda' if cuda_available else 'cpu')
        print(f'Device in use: {device}')

        if cuda_available:
            cuda_version = torch.version.cuda
            cudnn_version = torch.backends.cudnn.version()
            print(f'CUDA version: {cuda_version}')
            print(f'cuDNN version: {cudnn_version}')
            print()

            gpu_count = torch.cuda.device_count()
            print(f'Number of available GPUs: {gpu_count}')
            print()

            for gpu_id in range(gpu_count):
                print(f'GPU ID: {gpu_id}')
                print(f'GPU Name: {torch.cuda.get_device_name(gpu_id)}')
                print(f'GPU Compute Capability: {torch.cuda.get_device_capability(gpu_id)}')
                print()
    else:
        print("CUDA information unavailable (PyTorch not installed).")

    print()

    # Ray cluster info
    if ray_available:
        ray_initialization = False

        try:
            if not ray.is_initialized():
                ray.init(ignore_reinit_error=True)
                ray_initialization = True

            if ray.is_initialized():
                resources = ray.cluster_resources()
                print('Number of CPUs accessible to Ray:', resources.get('CPU', 0))
                print('Number of GPUs accessible to Ray:', resources.get('GPU', 0))
            else:
                print('Ray is not initialized.')

        except Exception as e:
            print(f"Ray initialization failed: {e}")

        if ray_initialization:
            ray.shutdown()
    else:
        print("Ray cluster information unavailable (Ray not installed).")

    print()


if __name__ == '__main__':
    environment_information()
