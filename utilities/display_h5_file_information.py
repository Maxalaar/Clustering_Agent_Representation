from pathlib import Path
import h5py


from pathlib import Path
import h5py

from pathlib import Path
import h5py
from filelock import FileLock


def display_h5_file_information(h5_file_path: Path):
    try:
        # Taille du fichier sur le disque
        file_size_bytes = h5_file_path.stat().st_size
        file_size_gb = file_size_bytes / (1024 ** 3)  # Conversion en GB
        lock = FileLock(str(h5_file_path) + ".lock")
        with lock:
            with h5py.File(h5_file_path, 'r') as h5_file:
                print(f"File Information: {h5_file_path}")
                print(f"Size on disk: {file_size_gb:.3f} GB\n")  # Affichage en GB

                # Calcul de la taille en RAM
                def inspect_group(group, indent=0):
                    total_ram_bytes = 0
                    for key in group.keys():
                        item = group[key]
                        print(" " * indent + f"{key}:")
                        if isinstance(item, h5py.Group):
                            print(" " * (indent + 2) + "Group")
                            total_ram_bytes += inspect_group(item, indent + 4)
                        elif isinstance(item, h5py.Dataset):
                            print(" " * (indent + 2) + f"Dataset - Shape: {item.shape}, Dtype: {item.dtype}")
                            # Calcul de la taille du dataset en RAM
                            dtype_size = item.dtype.itemsize
                            num_elements = item.size
                            total_ram_bytes += dtype_size * num_elements
                            # Affichage des attributs
                            for attr in item.attrs:
                                print(" " * (indent + 4) + f"Attribute '{attr}': {item.attrs[attr]}")
                    return total_ram_bytes

                total_ram_bytes = inspect_group(h5_file)
                total_ram_gb = total_ram_bytes / (1024 ** 3)  # Conversion en GB
                print(f"\nSize in RAM when loaded: {total_ram_gb:.3f} GB\n")

    except Exception as error:
        raise RuntimeError(f"Failed to process the file: {error}")
