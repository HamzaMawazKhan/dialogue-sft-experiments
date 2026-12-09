"""Deterministic shared data; filter once using every model/prompt variant."""

from pathlib import Path
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer
from .config import SMALL_MODEL, LARGE_MODEL, ORIGINAL_PROMPT, ONE_SENTENCE_PROMPT
from .storage import read_json, write_json


def conversation(row, prompt=ORIGINAL_PROMPT):
    return {
        "prompt": [
            {"role": "user", "content": prompt.format(dialogue=row["dialogue"])}
        ],
        "completion": [{"role": "assistant", "content": row["summary"]}],
    }


def prepare_shared_data(root, max_length=1024, seed=42):
    """Use the intersection of fitting examples; never silently truncate labels."""
    path = Path(root) / f"shared-data-{max_length}-{seed}.json"
    if path.exists():
        return read_json(path)
    raw = load_dataset("knkarthick/dialogsum")
    tokenizers = [
        AutoTokenizer.from_pretrained(model) for model in (SMALL_MODEL, LARGE_MODEL)
    ]

    def fits(row):
        for tokenizer in tokenizers:
            for prompt in (ORIGINAL_PROMPT, ONE_SENTENCE_PROMPT):
                pair = conversation(row, prompt)
                ids = tokenizer.apply_chat_template(
                    pair["prompt"] + pair["completion"], tokenize=True
                )
                if len(ids) > max_length:
                    return False
        return True

    result = {"seed": seed, "max_length": max_length, "dataset": "knkarthick/dialogsum"}
    for split, count in (("train", 4000), ("validation", 200)):
        selected = []
        # Preserve original indices as well as the shuffled, nested sampling order.
        indexed = raw[split].add_column("source_index", list(range(len(raw[split]))))
        for row in indexed.shuffle(seed=seed):
            if fits(row):
                selected.append(dict(row))
            if len(selected) == count:
                break
        if len(selected) != count:
            raise ValueError(
                f"Only {len(selected)} fitting {split} rows; need {count}."
            )
        result[split] = selected
    write_json(path, result)
    return result


def datasets_for_run(shared, cfg):
    train = Dataset.from_list(
        [conversation(row, cfg.prompt) for row in shared["train"][: cfg.train_size]]
    )
    # Always score the same summaries under the original prompt.
    validation = Dataset.from_list(
        [conversation(row) for row in shared["validation"][: cfg.validation_size]]
    )
    generation = shared["validation"][100 : 100 + cfg.generation_size]
    return train, validation, generation


def test_rows(root, count=100, seed=42):
    path = Path(root) / f"test-examples-{count}-{seed}.json"
    if path.exists():
        return read_json(path)
    dataset = load_dataset("knkarthick/dialogsum", split="test")
    indexed = dataset.add_column("source_index", list(range(len(dataset))))
    rows = list(indexed.shuffle(seed=seed).select(range(count)))
    write_json(path, rows)
    return rows
