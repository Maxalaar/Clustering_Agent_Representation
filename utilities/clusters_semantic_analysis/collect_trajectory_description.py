from pathlib import Path

def collect_trajectory_description(path: Path):
    """
    Iterate over all .txt files inside the given path, read each file's content,
    and return the list of all such contents.

    Args:
        path (Path): The directory containing the .txt files.

    Returns:
        list: A list of strings, each being the content of a .txt file.
    """
    results = []

    # Safety: check that the directory exists
    if not path.exists():
        raise FileNotFoundError(f"The directory {path} does not exist.")

    for txt_file in path.glob("*.txt"):
        with open(txt_file, "r", encoding="utf-8") as f:
            content = f.read()
        results.append(content)

    return results
