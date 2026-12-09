"""Deterministic generation; tokenizers and prompts are explicit arguments."""

import torch
from .data import conversation


@torch.inference_mode()
def generate(model, tokenizer, rows, prompt, max_new_tokens=100):
    model.eval()
    outputs = []
    for row in rows:
        messages = conversation(row, prompt)["prompt"]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt", truncation=False).to(model.device)
        if (
            inputs["input_ids"].shape[1] + max_new_tokens
            > model.config.max_position_embeddings
        ):
            raise ValueError(
                "Evaluation input exceeds the model context; no silent truncation."
            )
        ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        tokens = ids[0, inputs["input_ids"].shape[1] :]
        outputs.append(
            {
                "source_index": row["source_index"],
                "dialogue": row["dialogue"],
                "reference": row["summary"],
                "prediction": tokenizer.decode(
                    tokens, skip_special_tokens=True
                ).strip(),
                "capped": len(tokens) == max_new_tokens
                and int(tokens[-1]) != tokenizer.eos_token_id,
            }
        )
    return outputs
