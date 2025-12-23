from pathlib import Path

from transformers import ProcessorMixin, PreTrainedModel


def describe_one_trajectory(
    model: PreTrainedModel,
    processor: ProcessorMixin,
    instruction: str,
    video: Path,
    number_frames: int,
    max_new_tokens: int,
):

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "video", "video": video.__str__()},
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