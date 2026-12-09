"""Experiment definitions. No models are loaded when this module is imported."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json

ORIGINAL_PROMPT = (
    "Summarize the following dialogue in one or two sentences.\n\n{dialogue}"
)
ONE_SENTENCE_PROMPT = (
    "Summarize the following dialogue in exactly one sentence.\n\n{dialogue}"
)
SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass(frozen=True)
class Experiment:
    model_id: str = SMALL_MODEL
    train_size: int = 1000
    learning_rate: float = 2e-4
    rank: int = 16
    completion_only_loss: bool = True
    prompt: str = ORIGINAL_PROMPT
    updates: int = 250
    max_length: int = 1024
    batch_size: int = 1
    accumulation_steps: int = 16
    validation_size: int = 100
    generation_size: int = 5
    max_new_tokens: int = 100
    eval_steps: int = 25
    seed: int = 42

    @property
    def alpha(self):
        """Keep alpha/r constant when comparing ranks."""
        return 2 * self.rank

    def fingerprint(self):
        payload = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


BASE = Experiment()
EXPERIMENTS = {
    "baseline": BASE,
    "data_200": replace(BASE, train_size=200),
    "data_4000": replace(BASE, train_size=4000),
    "lr_low": replace(BASE, learning_rate=2e-5),
    "lr_high": replace(BASE, learning_rate=2e-3),
    "rank_4": replace(BASE, rank=4),
    "rank_64": replace(BASE, rank=64),
    "all_tokens": replace(BASE, completion_only_loss=False),
    "one_sentence": replace(BASE, prompt=ONE_SENTENCE_PROMPT),
    "model_1_5b": replace(BASE, model_id=LARGE_MODEL),
}
PAIRS = {
    "data_size": ("data_200", "data_4000"),
    "learning_rate": ("lr_low", "lr_high"),
    "rank": ("rank_4", "rank_64"),
    "loss_objective": ("baseline", "all_tokens"),
    "prompt": ("baseline", "one_sentence"),
    "model_size": ("baseline", "model_1_5b"),
}
