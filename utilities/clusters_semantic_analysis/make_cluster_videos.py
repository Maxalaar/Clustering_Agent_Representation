import cv2
import numpy as np
from pathlib import Path


def make_cluster_videos(
    renderings: np.ndarray,
    cluster_labels: np.ndarray,
    save_path: Path,
    fps: int = 15,
    min_steps_per_video: int = 10,
):
    """
    Create videos corresponding to consecutive segments where the agent stays
    in the same cluster. Each segment produces one video. The videos are saved
    in a folder dedicated to the cluster ID.

    Parameters
    ----------
    renderings : np.ndarray
        Array of frames with shape (N, H, W, C). Must be uint8.
    cluster_labels : np.ndarray
        Array of shape (N,), containing cluster labels for each frame index.
    save_path : Path
        Base directory where cluster videos will be saved. One subfolder per cluster.
    fps : int, optional
        Frames per second of the generated videos (default = 25).
    min_steps_per_video : int, optional
        Minimum number of frames required to create a video.
        If a segment is shorter, the video is skipped.
    """

    assert len(renderings) == len(cluster_labels), \
        "renderings and cluster_labels must have the same length"

    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    # Detect segments where the cluster remains constant
    segments = []
    start = 0

    for i in range(1, len(cluster_labels)):
        if cluster_labels[i] != cluster_labels[i - 1]:  # end of current segment
            segments.append((cluster_labels[start], start, i))
            start = i
    segments.append((cluster_labels[start], start, len(cluster_labels)))  # last segment

    # For each segment -> save video
    for cluster_id, start_idx, end_idx in segments:
        frames = renderings[start_idx:end_idx]

        # Vérification du nombre minimal de steps
        if len(frames) < min_steps_per_video:
            continue

        # Create directory for this cluster if needed
        cluster_dir = save_path / f"cluster_{cluster_id}"
        cluster_dir.mkdir(exist_ok=True)

        # Count existing videos to generate video_X.mp4
        existing_videos = list(cluster_dir.glob("video_*.mp4"))
        video_index = len(existing_videos)
        filename = cluster_dir / f"video_{video_index}.mp4"

        # Video dimensions
        h, w, c = frames[0].shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(filename), fourcc, fps, (w, h))

        # Write frames
        for frame in frames:
            writer.write(frame[..., ::-1] if frame.shape[-1] == 3 else frame)

        writer.release()

    print("All cluster segment videos have been generated for one episode.")