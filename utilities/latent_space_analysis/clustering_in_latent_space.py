import numpy as np
from cuml import KMeans


def clustering(
        data: np.array,
        number_clusters: int,
        clustering_arguments: dict = {},
):
    clustering_model = KMeans(n_clusters=number_clusters, **clustering_arguments)
    clustering_model.fit(data)
    clustering_function = clustering_model.predict

    cluster_labels = clustering_function(data)
    return cluster_labels, clustering_function
