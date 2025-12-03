from pathlib import Path
from typing import List, Optional


def find_matching_paths(paths: List[Path], target_parts: List[str]) -> List[Path]:
    """
    Trouve tous les chemins dans une liste de chaînes qui contiennent tous les éléments cibles.

    Args:
        paths: Liste de chemins sous forme de chaînes de caractères.
        target_parts: Liste des chaînes à rechercher dans le chemin.

    Returns:
        Liste des Paths qui contiennent tous les éléments cibles.
    """
    matching_paths = []
    for path_str in paths:
        path = Path(path_str)
        if all(part in path.parts for part in target_parts):
            matching_paths.append(path)
    return matching_paths