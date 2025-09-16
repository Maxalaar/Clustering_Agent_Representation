import numpy as np
import torch
from cuml import TSNE


def latent_space_projection_2d(
    embeddings: np.array,
    projection_2d_arguments: dict = {},
):
    projector_2d = TSNE(n_components=2, **projection_2d_arguments)
    flattened_embeddings = embeddings.reshape(embeddings.shape[0], -1)
    projection_2d = projector_2d.fit_transform(flattened_embeddings)

    return projection_2d
