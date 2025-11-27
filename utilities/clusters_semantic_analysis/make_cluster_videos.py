import os
import cv2
import re


def make_cluster_videos(input_path: str, output_path: str, fps: int = 25):
    """
    Create one video per cluster folder. Images inside clusters must be named like: image_123.png
    Sorting is done by the numeric part of the filename.

    Parameters
    ----------
    input_path : str
        Directory containing cluster folders.
    output_path : str
        Directory where videos will be stored.
    fps : int, optional
        Frames per second of the generated videos (default = 25).
    """

    # Regex to extract number from "image_123.png"
    number_pattern = re.compile(r"(\d+)")

    def extract_number(filename: str):
        match = number_pattern.search(filename)
        return int(match.group(0)) if match else float("inf")

    # Create output folder if it doesn't exist
    os.makedirs(output_path, exist_ok=True)

    # Loop through directories containing "cluster"
    for item in os.listdir(input_path):
        cluster_path = os.path.join(input_path, item)

        if not os.path.isdir(cluster_path) or not item.startswith("cluster"):
            continue

        # Extract only the cluster number
        cluster_number_match = re.search(r"cluster_(\d+)", item)
        if cluster_number_match:
            cluster_number = cluster_number_match.group(1)
        else:
            print(f"Could not extract cluster number from {item}, skipping...")
            continue

        # Collect image paths and sort numerically
        images = [
            f for f in os.listdir(cluster_path)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        images = sorted(images, key=extract_number)
        images = [os.path.join(cluster_path, img) for img in images]

        if not images:
            print(f"No images found in {item}, skipping...")
            continue

        # Read first image to get dimensions
        first_img = cv2.imread(images[0])
        height, width, _ = first_img.shape

        # Filename is only the cluster number
        video_filename = os.path.join(output_path, f"{cluster_number}.mp4")
        print(f"Creating video: {video_filename}")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(video_filename, fourcc, fps, (width, height))

        # Add frames
        for img_path in images:
            frame = cv2.imread(img_path)
            if frame is None:
                print(f"Error loading {img_path}, skipping...")
                continue
            video_writer.write(frame)

        video_writer.release()
        print(f"Saved video for cluster {cluster_number}")

    print("All cluster videos have been generated.")


if __name__ == '__main__':
    input_path = '/home/malaarabiou/Programming_Projects/Pycharm_Projects/Clustering_Agent_Latent_Space/experiments/atari/surround/latent_space_analysis/base/4_clusters/version_0'
    output_path = '/home/malaarabiou/Programming_Projects/Pycharm_Projects/Clustering_Agent_Latent_Space/experiments/atari/surround/videos/cluster_videos/debug'
    make_cluster_videos(input_path=input_path, output_path=output_path)
