"""Notebook helpers: train in isolated workers and return saved results."""

from pathlib import Path
from .cli import run_worker
from .config import EXPERIMENTS
from .runtime import model_dtype
from .storage import read_json


def experiment(name, root):
    """Reuse a matching result, or run one condition in a fresh GPU process."""
    root = Path(root)
    path = root / name / "result.json"
    if path.exists():
        result = read_json(path)
        if result["fingerprint"] != EXPERIMENTS[name].fingerprint() or result[
            "base_precision"
        ] != str(model_dtype()):
            raise ValueError("Saved settings differ; choose a fresh output root.")
        if not (root / name / "adapter" / "adapter_config.json").exists():
            raise FileNotFoundError("The saved adapter is missing.")
        return result
    if run_worker("run", name, root):
        raise RuntimeError(f"{name} failed; inspect its output and failure.json.")
    return read_json(path)


def evaluate(name, root, count=100):
    """Evaluate a saved adapter in a fresh process, then read its ROUGE results."""
    root = Path(root)
    run = experiment(name, root)
    path = root / name / f"test-rouge-{count}.json"
    if path.exists():
        result = read_json(path)
        if result["fingerprint"] != run["fingerprint"]:
            raise ValueError("Saved evaluation belongs to different settings.")
        return result
    if run_worker("score", name, root, count):
        raise RuntimeError(f"Evaluation of {name} failed; inspect its output.")
    return read_json(path)
