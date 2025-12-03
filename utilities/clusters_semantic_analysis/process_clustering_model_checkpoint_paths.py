from pathlib import Path


def process_clustering_model_checkpoint_paths(clustering_model_checkpoint_paths: Path):
    all_clustering_model_checkpoint_paths = []

    if not clustering_model_checkpoint_paths.is_absolute():
        path = Path.cwd() / clustering_model_checkpoint_paths
    else:
        path = clustering_model_checkpoint_paths

    if path.is_dir():
        all_clustering_model_checkpoint_paths = all_clustering_model_checkpoint_paths + [file.resolve() for file in Path(path).rglob("*.pkl")]

    elif path.is_file() and path.suffix == '.pkl':
        print(f"Checkpoint file: {path}")
        all_clustering_model_checkpoint_paths.append(path)
    else:
        print(f"Warning: {path} is neither a directory containing .pkl files nor a valid .pkl file.")

    print("\nFinal list of checkpoints used:")
    for checkpoint in all_clustering_model_checkpoint_paths:
        print(f"  - {checkpoint}")

    return all_clustering_model_checkpoint_paths