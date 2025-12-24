import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor

from configurations.structure.clusters_semantic_analysis_configuration import ClustersSemanticAnalysisConfiguration
from utilities.load_from_json import load_from_json


def evaluate_cluster_descriptions(
    clusters_semantic_analysis_configuration: ClustersSemanticAnalysisConfiguration,
    video_cluster_directory_path: Path,
    text_cluster_directory_path: Path,
):
    model = clusters_semantic_analysis_configuration.class_model_trajectory_description.from_pretrained(
        clusters_semantic_analysis_configuration.name_model_evaluate_description,
        dtype="auto",
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(
        clusters_semantic_analysis_configuration.name_model_evaluate_description
    )

    videos = list(video_cluster_directory_path.rglob("*.mp4"))
    selected_videos = random.sample(videos, min(clusters_semantic_analysis_configuration.number_sample_evaluate_description, len(videos)))

    cluster_descriptions = load_from_json(
        text_cluster_directory_path / "cluster_descriptions"
    )
    list_cluster_descriptions = [
        cluster_descriptions[k]
        for k in sorted(cluster_descriptions.keys(), key=int)
    ]

    # Build the options text
    options_text = ""
    for idx, desc in enumerate(list_cluster_descriptions):
        options_text += "--- " + str(idx) + " ---"
        options_text += "\n"
        options_text += desc
        options_text += "\n"
        options_text += "\n"

    prompt: str = clusters_semantic_analysis_configuration.instruction_evaluate_description + options_text
    print('Prompt use:')
    print(prompt)

    # Prepare token ids corresponding to answers "1", "2", ..., "5"
    tokenizer = processor.tokenizer
    label_token_ids = []
    for i in range(0, len(list_cluster_descriptions)):
        encoded = tokenizer.encode(str(i), add_special_tokens=False)
        label_token_ids.append(encoded[0])

    real_cluster_index = []
    predicted_cluster_index = []

    for video in selected_videos:
        print("-- video --")
        video: Path = video

        # Ground-truth cluster index inferred from directory name
        real_cluster_index.append(int(video.parent.name[-1]))

        # Build messages expected by the processor (video + text prompt)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video.__str__()},
                    {"type": "text", "text": prompt,}
                ],
            }
        ]

        # Tokenize / prepare inputs for generation
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            load_audio_from_video=False,
            num_frames=clusters_semantic_analysis_configuration.frames_per_video_evaluate_description,
            fps=None,
        ).to(model.device)

        # Generate a single token (the description index) and retrieve logits
        with torch.no_grad():
            generation_output = model.generate(
                **inputs,
                return_dict_in_generate=True,
                output_scores=True,
                do_sample=False,
            )

        # Retrieve logits for the first generation step (batch size = 1)
        logits_step0 = generation_output.scores[0][0]

        # Convert logits to probabilities
        probabilities = torch.softmax(logits_step0, dim=-1)

        # Extract probability for each description option
        option_probabilities = []
        for token_id in label_token_ids:
            option_probabilities.append(probabilities[token_id].item())

        option_probabilities = np.array(option_probabilities)

        # Predicted description = argmax probability
        best_idx = int(np.argmax(option_probabilities))
        predicted_cluster_index.append(best_idx)

        # Debug output
        print("Option probabilities: ", option_probabilities.tolist())
        print("Predicted: ", best_idx)
        print("Truth: ", int(video.parent.name[-1]))

    # Convert to numpy arrays
    real_cluster_index = np.array(real_cluster_index)
    predicted_cluster_index = np.array(predicted_cluster_index)

    # Compute accuracy (ignore invalid predictions marked as -1)
    valid_mask = predicted_cluster_index >= 0
    if valid_mask.sum() == 0:
        accuracy = float("nan")
    else:
        accuracy = np.mean(
            real_cluster_index[valid_mask]
            == predicted_cluster_index[valid_mask]
        )

    print(f"{real_cluster_index} (True)")
    print(f"{predicted_cluster_index} (Predicted)")
    print(f"Accuracy: {accuracy:.2f}")