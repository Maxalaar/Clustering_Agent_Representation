from typing import List
import torch
import torch.nn.functional as F
from qwen_omni_utils import process_mm_info


def embed_texts(model, processor, texts: List[str]):
    with torch.no_grad():
        text_kwargs = {
            "truncation": True,
            "padding": True,
            "max_length": 204800,
        }

        messages = []

        for text in texts:
            messages.append([{
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": text
                    },
                ]
            }])

        inputs = processor.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)

        batch_dict = processor(
            text=inputs,
            return_tensors="pt",
            text_kwargs=text_kwargs,
        )

        batch_dict = {k: v.to(model.device) for k, v in batch_dict.items()}
        last_hidden_states = model(**batch_dict, output_hidden_states=True).hidden_states[-1]
        # Average Pooling
        attention_mask = batch_dict["attention_mask"]
        last_hidden_states_masked = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
        embedding = last_hidden_states_masked.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
        embedding = F.normalize(embedding, dim=-1)

        return list(embedding)
