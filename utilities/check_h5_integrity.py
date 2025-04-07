from pathlib import Path

import h5py

from utilities.display_h5_file_information import display_h5_file_information


def check_hdf5_integrity(file_path):
    """
    Checks if the specified HDF5 file is valid and readable.

    Parameters:
        file_path (str): Path to the HDF5 file.

    Returns:
        bool: True if the file is valid and readable, False otherwise.
    """
    # Check if the file is a valid HDF5 file
    if not h5py.is_hdf5(file_path):
        print(f"The file '{file_path}' is not a valid HDF5 file.")
        return False

    # Try opening and reading the file contents
    try:
        with h5py.File(file_path, 'r') as f:
            # Visit all objects in the file to ensure they are readable
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    try:
                        obj[()]  # Try reading the dataset content
                    except Exception as e:
                        raise RuntimeError(f"Error reading dataset '{name}': {e}")

            f.visititems(visit)
        print(f"The file '{file_path}' is a valid and readable HDF5 file.")
        return True
    except Exception as e:
        print(f"Error opening or reading the file '{file_path}': {e}")
        return False

if __name__ == "__main__":
    file_path = '/home/malaarabiou/Programming_Projects/Pycharm_Projects/Clustering_Agent_Latent_Space/experiments/atari/pong/datasets/base/trajectory_dataset.h5'
    display_h5_file_information(Path(file_path))
    integrity_ok = check_hdf5_integrity(file_path)
    if integrity_ok:
        print("The file is intact.")
    else:
        print("The file is corrupted or unreadable.")
