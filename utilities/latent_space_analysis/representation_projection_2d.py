import warnings

import numpy as np
from pathlib import Path

from bokeh.io import reset_output
from bokeh.plotting import figure, output_file, save
from bokeh.palettes import Viridis256
import matplotlib.pyplot as plt

def representation_projection_2d(
    projection_2d: np.ndarray,
    cluster_labels: np.ndarray,
    save_path: Path,
    name: str = 'projection_2d',
):
    min_value = cluster_labels.min()
    max_value = cluster_labels.max()

    if max_value == min_value:
        warnings.warn(
            "Only one cluster detected, skipping color normalization.",
            category=UserWarning,
        )
        colors = [Viridis256[128]] * len(cluster_labels)
    else:
        normalized_values = (cluster_labels - min_value) / (max_value - min_value) * (len(Viridis256) - 1)
        colors = [Viridis256[int(val)] for val in normalized_values]

    plot = figure(
        title='Two-Dimensional Projection of Clustered Latent Space',
        width=800,
        height=600,
        output_backend='svg'
    )
    plot.scatter(projection_2d[:, 0], projection_2d[:, 1], size=5, color=colors, alpha=0.6)

    output_file(save_path / (name + ".html"))
    save(plot)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        projection_2d[:, 0],
        projection_2d[:, 1],
        c=cluster_labels,
        cmap='viridis',
        s=5,
        alpha=0.6
    )
    plt.xticks([])
    plt.yticks([])
    plt.gca().set_frame_on(False)
    plt.gca().axis('off')

    pdf_path = save_path / (name + ".pdf")
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')

    plt.close()
    del plot
    reset_output()
