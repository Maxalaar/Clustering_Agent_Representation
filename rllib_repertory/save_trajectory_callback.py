from pathlib import Path
import numpy as np
import base64
import pandas as pd
import io
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.env.single_agent_episode import SingleAgentEpisode


class SaveTrajectoryCallback(DefaultCallbacks):
    def __init__(
            self,
            directory_path: Path,
            save_rendering: bool = False,
            image_compression_function=None,
            image_compression_configuration={},
    ):
        super().__init__()
        self.directory_path = Path(directory_path)
        self.save_rendering = save_rendering
        self.rendering_by_episode = {}
        self.image_compression_function = image_compression_function
        self.image_compression_configuration = image_compression_configuration

        # Create directory if it doesn't exist
        self.directory_path.mkdir(parents=True, exist_ok=True)

    def on_episode_step(self, *, episode, env, env_index: int, **kwargs):
        if self.save_rendering:
            # Capture du rendu graphique
            rendering = env.envs[env_index].render()
            if episode.id_ not in self.rendering_by_episode:
                self.rendering_by_episode[episode.id_] = []

            if self.image_compression_function is not None:
                rendering = self.image_compression_function(image=rendering, **self.image_compression_configuration)

            self.rendering_by_episode[episode.id_].append(rendering)

    def on_sample_end(self, *, samples, **kwargs):
        for episode in samples:
            episode: SingleAgentEpisode
            self._save_episode_to_parquet(episode)

    def _save_episode_to_parquet(self, episode: SingleAgentEpisode):
        if episode.is_terminated:
            episode_data = {}

            # Observations
            observations = episode.get_observations()[:-1]
            episode_data['observations'] = observations

            # Action distribution inputs
            action_dist_inputs = episode.get_extra_model_outputs('action_dist_inputs')
            episode_data['action_distribution_inputs'] = action_dist_inputs

            # Actions
            actions = episode.get_actions()
            episode_data['actions'] = actions

            # Rewards
            rewards = episode.get_rewards()
            episode_data['rewards'] = rewards

            # Episode ID
            episode_data['episode_id'] = np.array([episode.id_] * len(actions))

            # Step numbers
            episode_data['step'] = np.array(list(range(episode.t_started, episode.t)))

            # Activations
            activations = episode.get_extra_model_outputs('activations')
            if activations is not None and not isinstance(activations, list):
                for activations_key in activations.keys():
                    if len(activations[activations_key]) > 0:
                        episode_data[activations_key] = activations[activations_key]

            # Renderings
            if self.save_rendering:
                renderings = self.rendering_by_episode[episode.id_]
                del self.rendering_by_episode[episode.id_]
                episode_data['renderings'] = np.array(renderings)

            for key in episode_data.keys():
                if len(episode_data[key].shape) > 1:
                    data_in_base_64 = []
                    for i in range(episode_data[key].shape[0]):
                        element = episode_data[key][i]
                        element_buffer = io.BytesIO()
                        np.save(element_buffer, element, allow_pickle=False)
                        data_in_base_64.append(base64.b64encode(element_buffer.getvalue())) # .decode("utf-8")
                    episode_data[key] = np.array(data_in_base_64)

            new_data_frame = pd.DataFrame(episode_data)
            file_path = self.directory_path / f"episode_{episode.id_}_agent_{episode.agent_id}_module_{episode.module_id}.parquet"
            new_data_frame.to_parquet(file_path, compression='snappy')
