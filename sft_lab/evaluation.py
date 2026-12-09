"""Held-out ROUGE evaluation and paired uncertainty estimates."""

from pathlib import Path
import numpy as np
from peft import PeftModel
from rouge_score.rouge_scorer import RougeScorer
from transformers import set_seed
from .config import ORIGINAL_PROMPT
from .data import test_rows
from .generation import generate
from .runtime import clear_memory
from .storage import read_json, write_json
from .training import load_base

METRICS = ("rouge1", "rouge2", "rougeL")


def score_outputs(outputs):
    scorer = RougeScorer(METRICS, use_stemmer=True)
    per_example = []
    for output in outputs:
        scores = scorer.score(output["reference"], output["prediction"])
        per_example.append({key: 100 * scores[key].fmeasure for key in METRICS})
    means = {key: float(np.mean([row[key] for row in per_example])) for key in METRICS}
    return {
        "means": means,
        "per_example": per_example,
        "outputs": outputs,
        "cap_hits": sum(row["capped"] for row in outputs),
    }


def paired_gains(before, after, seed=42):
    if len(before) != len(after) or not before:
        raise ValueError("Paired scoring requires equal, nonempty sample lists.")
    indices = np.random.default_rng(seed).integers(
        0, len(before), size=(2000, len(before))
    )
    result = {}
    for metric in METRICS:
        delta = np.array([a[metric] - b[metric] for b, a in zip(before, after)])
        low, high = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
        result[metric] = {
            "gain": float(delta.mean()),
            "low": float(low),
            "high": float(high),
        }
    return result


def evaluate_run(name, root, count=100):
    folder = Path(root) / name
    run = read_json(folder / "result.json")
    destination = folder / f"test-rouge-{count}.json"
    if destination.exists():
        return read_json(destination)
    if not (folder / "adapter" / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing trained adapter in {folder}.")
    cfg = run["config"]
    rows = test_rows(root, count, cfg["seed"])
    set_seed(cfg["seed"])
    base = tuned = None
    try:
        base, tokenizer = load_base(cfg["model_id"])
        before = score_outputs(
            generate(base, tokenizer, rows, ORIGINAL_PROMPT, cfg["max_new_tokens"])
        )
        write_json(folder / f"test-before-{count}.json", before)
        tuned = PeftModel.from_pretrained(
            base, str(folder / "adapter"), is_trainable=False
        )
        after = score_outputs(
            generate(tuned, tokenizer, rows, ORIGINAL_PROMPT, cfg["max_new_tokens"])
        )
        result = {
            "name": name,
            "test_size": count,
            "fingerprint": run["fingerprint"],
            "before": before,
            "after": after,
            "paired_gains": paired_gains(before["per_example"], after["per_example"]),
        }
        write_json(destination, result)
        return result
    finally:
        del base, tuned
        clear_memory()
