import json
from pathlib import Path

def collect_trajectory_description(path: Path):
    """
    Iterate over all .json files inside the given path, read each file's content,
    extract the value associated with the 'answer' key, and return the list of all such values.

    Args:
        path (Path): The directory containing the .json files.

    Returns:
        list: A list of values associated with the 'answer' key in each .json file.
    """
    results = []

    # Safety: check that the directory exists
    if not path.exists():
        raise FileNotFoundError(f"The directory {path} does not exist.")

    for json_file in path.glob("*.json"):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            if 'answer' in data:
                if data['answer'] is not None:
                    results.append(data['answer'])
            else:
                raise KeyError(f"The key 'answer' was not found in {json_file}")

    return results
