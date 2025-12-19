from pathlib import Path

from transformers import ProcessorMixin, PreTrainedModel


def describe_one_trajectory(
    model: PreTrainedModel,
    processor: ProcessorMixin,
    video_1_path: Path,
    number_frames: int,
    max_new_tokens: int,
):
    # text = (
    #     "Describe this video using the following structured format: "
    #     "a) Initial situation: [Describe the starting state, including key elements and their positions or conditions.] "
    #     "b) Evolution: [Detail the progression over time, highlighting significant changes, actions, or events as they unfold.] "
    #     "c) Final situation: [Describe the ending state, summarizing the outcome and any notable differences from the initial situation.]"
    # )

    text = (
        "Describe this video using the following structured format: "
        "a) Initial situation: [...] "
        "b) Evolution: [...] "
        "c) Final situation: [...]"
    )

    # text = (
    #     "Describe this video."
    # )

    # text = (
    #     "Describe this video using the following structured format: "
    #     "a) Initial situation: [...] "
    #     "b) Final situation: [...]"
    # )

    # text = """
    # You receive a short gameplay video sequence.
    # Do NOT describe the game, the rules, the score, or the visuals.
    # Only analyze the behavior of the entities in the scene.
    # """

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": video_1_path.__str__()},
                {
                    "type": "text",
                    "text": text,
                }
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        load_audio_from_video=False,
        num_frames=number_frames,
        fps=None,
    ).to(model.device)

    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

    generated_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return output_text[0]