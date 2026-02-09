import random
import re
import torch
import numpy as np
import gc

from logging import warning
from pathlib import Path
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

from configurations.structure.clusters_semantic_analysis_configuration import ClustersSemanticAnalysisConfiguration
from configurations.structure.experimentation_configuration import ExperimentationConfiguration
from utilities.save.load_from_json import load_from_json
from utilities.save.save_dictionary import save_dictionary


def evaluate_cluster_descriptions(
        experimentation_configuration: ExperimentationConfiguration,
        video_cluster_directory_path: Path,
        text_cluster_directory_path: Path,
):
    clusters_semantic_analysis_configuration: ClustersSemanticAnalysisConfiguration = experimentation_configuration.clusters_semantic_analysis_configuration

    # Set the save path
    save_path = experimentation_configuration.cluster_descriptions_evaluation_storage_path / clusters_semantic_analysis_configuration.name_analysis / video_cluster_directory_path.name

    # 1. Model & Processor Setup
    model = clusters_semantic_analysis_configuration.class_model_evaluate_description.from_pretrained(
        clusters_semantic_analysis_configuration.name_model_evaluate_description,
        dtype="auto",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(
        clusters_semantic_analysis_configuration.name_model_evaluate_description
    )

    # 2. Data Loading
    videos = list(video_cluster_directory_path.rglob("*.mp4"))
    selected_videos = random.sample(
        videos,
        min(clusters_semantic_analysis_configuration.number_sample_evaluate_description, len(videos))
    )

    cluster_descriptions = load_from_json(text_cluster_directory_path / "cluster_descriptions.json")
    list_cluster_descriptions = [
        cluster_descriptions[k]['answer']
        for k in sorted(cluster_descriptions.keys(), key=int)
    ]

    # 3. Build Prompt
    options_text = ""
    for idx, desc in enumerate(list_cluster_descriptions):
        options_text += f"--- {idx} ---\n{desc}\n\n"

    base_prompt = clusters_semantic_analysis_configuration.instruction_evaluate_description + options_text
    print(f"Prompt used:\n{base_prompt}")

    # 4. Prepare Label Token IDs
    tokenizer = processor.tokenizer
    label_token_ids = []
    for i in range(len(list_cluster_descriptions)):
        token_id = tokenizer.encode(str(i), add_special_tokens=False)
        label_token_ids.append(token_id)

    true_indices = []
    predicted_indices = []

    # 5. Inference Loop
    for video_path in selected_videos:
        print(f"\n-- Processing: {video_path.name} --")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": str(video_path)},
                    {"type": "text", "text": base_prompt}
                ],
            }
        ]

        with torch.inference_mode():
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

            generated_ids = model.generate(**inputs, max_new_tokens=clusters_semantic_analysis_configuration.max_new_token_evaluate_description)

            generated_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
            ]

            output_text = processor.batch_decode(
                generated_trimmed,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )[0].replace("<|im_end|>", "")

        if clusters_semantic_analysis_configuration.use_thinking_evaluate_description:
            if "</think>" in output_text:
                parts = output_text.split("</think>")
                thinking = parts[0].strip()
                answer = parts[1].strip()
            else:
                thinking = output_text.strip()
                answer = None
                warning("</think> tag not found. The model might have been cut off.")
        else:
            thinking = None
            answer = output_text.strip()


        print("Thinking: " + str(thinking))
        print("Answer: " + str(answer))

        if answer is not None:
            predicted_index = int(re.findall(r'\d+', answer)[-1]) if re.findall(r'\d+', answer) else None
            true_index = int(video_path.parent.name[-1])
            print(f"Truth: {true_index} | Predicted: {predicted_index}")
            true_indices.append(true_index)
            predicted_indices.append(predicted_index)
        
            result = {
                "video": str(video_path),
                "thinking": thinking,
                "answer": answer,
                "predicted": predicted_index,
                "truth": true_index,
            }

            save_dictionary(
                dictionary=result,
                name=video_path.name,
                path=save_path / str(true_index),
            )

    # 7. Metrics
    true_indices = np.array(true_indices)
    predicted_indices = np.array(predicted_indices)

    accuracy = np.mean(true_indices == predicted_indices)
    print(f"\nFinal Results:")
    print(f"True:      {true_indices}")
    print(f"Predicted: {predicted_indices}")
    print(f"Accuracy:  {accuracy:.2f}")

    
    del model
    del processor
    gc.collect()
    torch.cuda.empty_cache()

    return accuracy