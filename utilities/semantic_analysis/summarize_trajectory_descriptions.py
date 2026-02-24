import torch
from logging import warning
from transformers import ProcessorMixin, PreTrainedModel


def summarize_trajectory_descriptions(
    model: PreTrainedModel,
    processor: ProcessorMixin,
    intra_cluster_trajectory_description_list: list[str],
    instruction: str,
    max_new_token: int,
    use_thinking: bool,
):
    combined_description = "\n--- description ---\n".join(intra_cluster_trajectory_description_list)

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": instruction + '\n\n' + combined_description,
                }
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
        ).to(model.device)

        generated_ids = model.generate(**inputs, max_new_tokens=max_new_token)

        generated_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]

        output_text = processor.batch_decode(
            generated_trimmed,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )[0].replace("<|im_end|>", "")

    if use_thinking:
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

    return thinking, answer
