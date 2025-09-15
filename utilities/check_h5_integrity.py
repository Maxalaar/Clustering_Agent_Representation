import argparse
from pathlib import Path

import h5py

from utilities.display_h5_file_information import display_h5_file_information


def check_hdf5_integrity(file_path: Path):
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
    parser = argparse.ArgumentParser(description='Analyse of the clustering latent space for explainability.')
    parser.add_argument(
        '--h5_file_path',
        type=str,
        help="The path of h5 file (e.g., './experiments/cartpole/datasets/base/trajectory_dataset.h5')"
    )
    arguments = parser.parse_args()
    h5_file_path = Path(arguments.h5_file_path)

    display_h5_file_information(h5_file_path)
    integrity_ok = check_hdf5_integrity(h5_file_path)
    if integrity_ok:
        print("The file is intact.")
    else:
        print("The file is corrupted or unreadable.")
