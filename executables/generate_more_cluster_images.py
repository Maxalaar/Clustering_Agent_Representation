import argparse
import joblib
import torch

from pathlib import Path
from typing import List, Optional

from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from utilities.save.get_configuration_class import get_configuration_class
from utilities.save.get_surrogate_policy_name import get_surrogate_policy_name
from utilities.dataset.get_data import get_data
from utilities.latent_space_analysis.representation_clusters import representation_clusters
from lightning_repertory.load_surrogate_policy import load_surrogate_policy
from utilities.process_surrogate_policy_checkpoint_paths import process_surrogate_policy_checkpoint_paths


def generate_more_cluster_images(
        experimentation_configuration: ExperimentationConfiguration,
        trajectory_with_rendering_directory: Path,
        surrogate_policy_directory: Path,
        analysis_name: str,
        indexes_latent_space_to_clusterize: List[int],
        number_images: int,
        numbers_clusters: Optional[List[int]] = None,
        device=torch.device('cpu'),
):
    latent_space_analysis_configuration = experimentation_configuration.latent_space_analysis_configuration
    if numbers_clusters is None:
        numbers_clusters = latent_space_analysis_configuration.numbers_clusters

    surrogate_policy_checkpoint_paths = process_surrogate_policy_checkpoint_paths(surrogate_policy_directory)
    assert len(surrogate_policy_checkpoint_paths) > 0, f"No checkpoint found in '{surrogate_policy_directory}'."

    images_storage_path = experimentation_configuration.images_path / 'clusters' / analysis_name
    clustering_models_storage_path = experimentation_configuration.latent_space_analysis_storage_path / analysis_name / 'clustering_models'

    observations_with_rending, renderings = get_data(
        dataset_directory=trajectory_with_rendering_directory,
        column_names=['observations', 'renderings'],
        data_number=number_images,
        device=device,
        shuffle=False,
    )
    observations_with_rending = observations_with_rending.cpu().numpy()
    renderings = renderings.cpu().numpy()

    for surrogate_policy_checkpoint_path in surrogate_policy_checkpoint_paths:
        surrogate_policy_name = get_surrogate_policy_name(experimentation_configuration, surrogate_policy_checkpoint_path)
        surrogate_policy = load_surrogate_policy(surrogate_policy_checkpoint_path).eval().to(device)

        print(f'[{analysis_name}] Projecting {number_images} rendering observations ({surrogate_policy_name}).')
        with torch.no_grad():
            embeddings_with_rending = surrogate_policy.projection_clustering_space(
                observations=torch.Tensor(observations_with_rending),
                use_no_grade=True,
                device=device,
                batch_size=latent_space_analysis_configuration.batch_size_projection_clustering_space,
                indexes_latent_space_to_clusterize=indexes_latent_space_to_clusterize,
            )
            embeddings_with_rending = embeddings_with_rending.detach().cpu().numpy()

        del surrogate_policy

        for number_clusters in numbers_clusters:
            number_clusters_name = f'{number_clusters}_clusters'
            clustering_model_path = clustering_models_storage_path / number_clusters_name / surrogate_policy_name / 'kmeans_model.pkl'
            if not clustering_model_path.exists():
                print(f'  SKIP {number_clusters_name}/{surrogate_policy_name} : {clustering_model_path} introuvable (pas encore analysé).')
                continue

            clustering_model = joblib.load(clustering_model_path)

            # Not create_directory(): that wipes the whole folder, which also holds the
            # silhouette/2D-projection plots produced by the original analysis run.
            number_clusters_images_storage_path = images_storage_path / number_clusters_name / surrogate_policy_name
            number_clusters_images_storage_path.mkdir(parents=True, exist_ok=True)

            representation_clusters(
                embeddings=embeddings_with_rending,
                renderings=renderings,
                save_path=number_clusters_images_storage_path,
                clustering_model=clustering_model,
            )
            print(f'  OK -> {number_clusters_images_storage_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=(
            'Regenerate MORE cluster illustration images by reusing the already-fitted '
            'clustering models (kmeans_model.pkl) saved by executables/latent_space_analysis.py. '
            'No clustering refit, no metrics recomputation: only a forward pass on extra '
            'rendered frames + predict() + save images. Much cheaper than a full rerun.'
        )
    )
    parser.add_argument('--experimentation_configuration_file', type=str, required=True)
    parser.add_argument('--trajectory_with_rendering_directory', type=str, required=True)
    parser.add_argument('--surrogate_policy_directory', type=str, required=True)
    parser.add_argument('--number_images', type=int, default=3000, help='Rendered frames to use (default: 3000).')
    parser.add_argument('--layers', type=int, nargs='+', default=None, help='Subset of layers to process (default: all layers of the config).')
    parser.add_argument('--numbers_clusters', type=int, nargs='+', default=None, help='Subset of k values to process (default: all in the config).')
    parser.add_argument('--device', type=str, default='cpu')
    arguments = parser.parse_args()

    configuration_class = get_configuration_class(arguments.experimentation_configuration_file)

    trajectory_with_rendering_directory = Path(arguments.trajectory_with_rendering_directory)
    if not trajectory_with_rendering_directory.is_absolute():
        trajectory_with_rendering_directory = Path.cwd() / trajectory_with_rendering_directory

    surrogate_policy_directory = Path(arguments.surrogate_policy_directory)
    if not surrogate_policy_directory.is_absolute():
        surrogate_policy_directory = Path.cwd() / surrogate_policy_directory

    device = torch.device(arguments.device)

    all_layers = configuration_class.latent_space_analysis_configuration.indexes_latent_space_to_clusterize

    if all_layers and len(all_layers) > 1:
        # Same convention as executables/latent_space_analysis.py: one analysis (and
        # one output folder) per layer, named 'layer_<L>'.
        layers_to_process = arguments.layers if arguments.layers is not None else all_layers
        for layer_index in layers_to_process:
            assert layer_index in all_layers, f"Layer {layer_index} was not analysed by this config ({all_layers})."
            print(f'\n========== Layer {layer_index} ==========\n')
            generate_more_cluster_images(
                experimentation_configuration=configuration_class,
                trajectory_with_rendering_directory=trajectory_with_rendering_directory,
                surrogate_policy_directory=surrogate_policy_directory,
                analysis_name=f'layer_{layer_index}',
                indexes_latent_space_to_clusterize=[layer_index],
                number_images=arguments.number_images,
                numbers_clusters=arguments.numbers_clusters,
                device=device,
            )
    else:
        assert arguments.layers is None, "This config only analysed a single layer; --layers is not applicable."
        generate_more_cluster_images(
            experimentation_configuration=configuration_class,
            trajectory_with_rendering_directory=trajectory_with_rendering_directory,
            surrogate_policy_directory=surrogate_policy_directory,
            analysis_name=configuration_class.latent_space_analysis_configuration.analysis_name,
            indexes_latent_space_to_clusterize=all_layers,
            number_images=arguments.number_images,
            numbers_clusters=arguments.numbers_clusters,
            device=device,
        )
