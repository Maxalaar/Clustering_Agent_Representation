import numpy as np
from pathlib import Path
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip


def make_cluster_videos(
    renderings: np.ndarray,
    cluster_labels: np.ndarray,
    save_path: Path,
    frame_per_second: int = 15,
    min_steps_per_video: int = 10,
    min_steps_same_cluster: int = 5,
):
    """
    Create videos corresponding to consecutive segments where the agent stays
    in the same cluster, except that very short interruptions (less than
    `min_steps_same_cluster`) do NOT break the segment.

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
    min_steps_same_cluster : int, optional
        Minimal number of consecutive frames required to consider
        a true change of cluster. Shorter interruptions are ignored.
    """

    assert len(renderings) == len(cluster_labels), \
        "renderings and cluster_labels must have the same length"

    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    # Build a corrected label sequence where short interruptions are removed
    corrected_labels = cluster_labels.copy()

    start = 0
    for i in range(1, len(cluster_labels)):
        if cluster_labels[i] != cluster_labels[i - 1]:
            # Tentative end of a segment
            seg_start = start
            seg_end = i
            seg_len = seg_end - seg_start

            # If the segment is too short, overwrite it with previous cluster
            if seg_len < min_steps_same_cluster and seg_start > 0:
                corrected_labels[seg_start:seg_end] = corrected_labels[seg_start - 1]

            start = i

    # --- Last segment ---
    last_seg_len = len(cluster_labels) - start
    if last_seg_len < min_steps_same_cluster and start > 0:
        corrected_labels[start:] = corrected_labels[start - 1]

    # Detect segments in the corrected sequence
    segments = []
    start = 0

    for i in range(1, len(corrected_labels)):
        if corrected_labels[i] != corrected_labels[i - 1]:
            segments.append((corrected_labels[start], start, i))
            start = i

    segments.append((corrected_labels[start], start, len(corrected_labels)))

    # Generate videos for each segment
    for cluster_id, start_idx, end_idx in segments:
        frames = renderings[start_idx:end_idx]

        if len(frames) < min_steps_per_video:
            continue

        cluster_dir = save_path / f"cluster_{cluster_id}"
        cluster_dir.mkdir(exist_ok=True)

        existing_videos = list(cluster_dir.glob("video_*.mp4"))
        video_index = len(existing_videos)
        filename = cluster_dir / f"video_{video_index}.mp4"

        # Ensure uint8
        frames = frames.astype(np.uint8)

        # MoviePy expects RGB (which your array already is normally)
        clip = ImageSequenceClip(list(frames), fps=frame_per_second)

        clip.write_videofile(
            str(filename),
            codec="libx264",        # H.264 (most widespread)
            audio=False,            # No audio track
            preset="medium",        # Good compression/speed balance
            ffmpeg_params=["-pix_fmt", "yuv420p"],  # Max compatibility
            threads=4,
            logger=None,
        )

        clip.close()

    print("All cluster segment videos have been generated for one episode.")
