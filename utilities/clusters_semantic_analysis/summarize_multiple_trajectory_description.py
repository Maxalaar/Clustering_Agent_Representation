from transformers import ProcessorMixin, PreTrainedModel


def summarize_multiple_trajectory_description(
    model: PreTrainedModel,
    processor: ProcessorMixin,
    description_environment: str,
    intra_cluster_trajectory_description_list: list[str],
    instruction: str,
    max_new_token: int,
):
    combined_description = "\n--- description ---\n".join(intra_cluster_trajectory_description_list)

    text = (
        "Summarize these descriptions by focusing on what remains invariant across all situations, by following this structure:"
        "a) Initial situation: [...] "
        "b) Evolution: [...] "
        "c) Final situation: [...]"
    )

    # text = (
    #     "Summarize these descriptions by focusing on what remains invariant across all situations."
    # )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    # "text": instruction + '\n\n' + combined_description,    # '\n\n' +  description_environment +
                    "text": text + '\n\n' + combined_description,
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
    ).to(model.device)

    generated_ids = model.generate(**inputs, max_new_tokens=max_new_token)

    generated_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    return output_text[0]
