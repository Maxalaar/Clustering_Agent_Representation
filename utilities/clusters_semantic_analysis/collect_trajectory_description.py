import yaml
from pathlib import Path
import warnings

def collect_trajectory_description(path: Path):
    """
    Iterate over all .yml files inside the given path, load each file as a dictionary,
    extract the value associated with key '0', and return the list of all such values.
    A warning is emitted if a file does not contain key '0'.
    """
    results = []

    # Safety: check that the directory exists
    if not path.exists():
        raise FileNotFoundError(f"The directory {path} does not exist.")

    for yml_file in path.glob("*.yml"):
        with open(yml_file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        # Ensure this file contains a dictionary
        if not isinstance(data, dict):
            warnings.warn(f"File {yml_file} does not contain a dictionary. Skipping.")
            continue

        # Add the value of key '1' or warn if missing
        if "1" in data:
            results.append(data["1"])
        else:
            warnings.warn(f"Key '1' not found in file {yml_file}. Skipping.")

    return results
