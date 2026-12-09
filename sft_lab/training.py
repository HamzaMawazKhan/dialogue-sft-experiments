"""One training implementation for every experiment, with common validation loss."""

from dataclasses import asdict
from pathlib import Path
import math
import hashlib
import json
import time
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    set_seed,
)
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers.trainer_utils import get_last_checkpoint
from .config import ORIGINAL_PROMPT, ONE_SENTENCE_PROMPT, TARGET_MODULES
from .data import datasets_for_run
from .generation import generate
from .runtime import clear_memory, device_name, environment, model_dtype
from .storage import read_json, write_json


class CommonValidationTrainer(SFTTrainer):
    """Use completion-only validation even when training on the full sequence.

    A dedicated evaluation collator avoids mutating the training collator.
    Both prompts are evaluated with ORIGINAL_PROMPT by datasets_for_run().
    """

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        """Use the same NLL loss without expensive vocabulary-wide entropy metrics.

        TRL preprocessing/collation and Trainer normalization remain unchanged.
        Entropy and token accuracy are not needed for these experiments.
        """
        inputs["use_cache"] = False
        return Trainer.compute_loss(
            self,
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )

    def get_eval_dataloader(self, eval_dataset=None):
        import copy

        original = self.data_collator
        evaluation_collator = copy.deepcopy(original)
        if not hasattr(evaluation_collator, "completion_only_loss"):
            raise RuntimeError(
                "Unsupported TRL collator: completion mask setting is missing."
            )
        evaluation_collator.completion_only_loss = True
        self.data_collator = evaluation_collator
        try:
            return super().get_eval_dataloader(eval_dataset)
        finally:
            self.data_collator = original


class PersistProgress(TrainerCallback):
    """Save progress after each update and reject numerical failures explicitly."""

    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key in ("loss", "eval_loss", "grad_norm"):
            value = (logs or {}).get(key)
            if value is not None and not math.isfinite(float(value)):
                raise FloatingPointError(
                    f"Non-finite {key} at update {state.global_step}."
                )
        memory = {}
        if torch.backends.mps.is_available():
            # Free unused allocations periodically; model/optimizer tensors stay live.
            if state.global_step % 25 == 0:
                torch.mps.empty_cache()
            memory = {
                "gpu_live_gib": torch.mps.current_allocated_memory() / 1024**3,
                "gpu_driver_gib": torch.mps.driver_allocated_memory() / 1024**3,
            }
        write_json(
            self.path, {"step": state.global_step, "logs": state.log_history, **memory}
        )


def load_base(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    # Native bf16 on M4, with fp32 LoRA adapters; no fp16 gradient scaler.
    # Every local experiment uses the same precision, including model-size pairs.
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=model_dtype(), attn_implementation="sdpa"
    ).to(device_name())
    return model, tokenizer


def validate_masks(trainer):
    for split in (trainer.train_dataset, trainer.eval_dataset):
        for row in split:
            mask = row.get("completion_mask")
            if mask is None or not any(mask[1:]):
                raise ValueError(
                    "An example has no usable summary labels; check formatting."
                )
    batch = next(iter(trainer.get_eval_dataloader()))
    if not (batch["labels"] == -100).any() or not (batch["labels"] != -100).any():
        raise ValueError(
            "Expected both ignored prompt tokens and supervised summary tokens."
        )


class SaveBestValidation(TrainerCallback):
    """Retain the best trained adapter without selecting on held-out test scores."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.metadata = self.folder / "best_validation.json"
        self.best = read_json(self.metadata) if self.metadata.exists() else None

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        loss = (metrics or {}).get("eval_loss")
        if state.global_step == 0 or loss is None:
            return
        if not math.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss.")
        if self.best is None or loss < self.best["validation_loss"]:
            model.save_pretrained(str(self.folder / "best_adapter"))
            self.best = {"step": state.global_step, "validation_loss": loss}
            write_json(self.metadata, self.best)


def run_experiment(name, cfg, root, shared, retain_best=False):
    folder = Path(root) / name
    result_path = folder / "result.json"
    if result_path.exists():
        result = read_json(result_path)
        if result["fingerprint"] != cfg.fingerprint() or result.get(
            "base_precision"
        ) != str(model_dtype()):
            raise ValueError(
                f"{folder} contains different settings; choose a new output root."
            )
        if not (folder / "adapter" / "adapter_config.json").exists():
            raise ValueError(f"{folder} has results but no saved adapter.")
        if retain_best and not (folder / "best_validation.json").exists():
            raise ValueError(f"{folder} has no retained best checkpoint.")
        return result
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "config.json").exists():
        if read_json(folder / "config.json") != asdict(cfg):
            raise ValueError(
                "Interrupted run has different settings; use a fresh output root."
            )
        old_environment = read_json(folder / "environment.json")
        if old_environment.get("base_precision") != str(model_dtype()):
            raise ValueError(
                "Interrupted run uses different precision; use a fresh output root."
            )
    checkpoints = folder / "checkpoints"
    resume = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
    write_json(folder / "config.json", asdict(cfg))
    write_json(folder / "environment.json", environment())
    clear_memory()
    set_seed(cfg.seed)
    model = trainer = None
    started = time.monotonic()
    try:
        model, tokenizer = load_base(cfg.model_id)
        train, validation, examples = datasets_for_run(shared, cfg)
        prompts = {"original": ORIGINAL_PROMPT, "one_sentence": ONE_SENTENCE_PROMPT}
        # The unchanged base model gives the same greedy outputs across experiments.
        # Cache those outputs once, keyed by model revision, precision, and inputs.
        baseline_key = hashlib.sha256(
            json.dumps(
                {
                    "model": cfg.model_id,
                    "revision": model.config._commit_hash,
                    "precision": str(model_dtype()),
                    "examples": examples,
                    "prompts": prompts,
                    "max_new_tokens": cfg.max_new_tokens,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()[:16]
        baseline_path = Path(root) / "base_outputs" / f"{baseline_key}.json"
        if baseline_path.exists():
            before = read_json(baseline_path)
        else:
            before = {
                key: generate(model, tokenizer, examples, prompt, cfg.max_new_tokens)
                for key, prompt in prompts.items()
            }
            write_json(baseline_path, before)
        lora = LoraConfig(
            r=cfg.rank,
            lora_alpha=cfg.alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=TARGET_MODULES,
            task_type="CAUSAL_LM",
        )
        model.config.use_cache = False
        args = SFTConfig(
            output_dir=str(folder / "checkpoints"),
            max_steps=cfg.updates,
            per_device_train_batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.accumulation_steps,
            per_device_eval_batch_size=1,
            prediction_loss_only=True,
            learning_rate=cfg.learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=0,
            optim="adamw_torch",
            max_grad_norm=1.0,
            max_length=cfg.max_length,
            completion_only_loss=cfg.completion_only_loss,
            assistant_only_loss=False,
            packing=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            fp16=False,
            bf16=False,
            seed=cfg.seed,
            data_seed=cfg.seed,
            logging_steps=1,
            logging_nan_inf_filter=False,
            eval_strategy="steps",
            eval_steps=cfg.eval_steps,
            save_strategy="steps",
            save_steps=cfg.eval_steps,
            save_total_limit=1,
            report_to="none",
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            disable_tqdm=True,
        )
        trainer = CommonValidationTrainer(
            model=model,
            args=args,
            train_dataset=train,
            eval_dataset=validation,
            processing_class=tokenizer,
            peft_config=lora,
            callbacks=[PersistProgress(folder / "progress.json")]
            + ([SaveBestValidation(folder)] if retain_best else []),
        )
        validate_masks(trainer)
        initial_loss = trainer.evaluate()["eval_loss"]
        trainer.train(resume_from_checkpoint=resume)
        final_loss = trainer.evaluate()["eval_loss"]
        if trainer.state.global_step != cfg.updates:
            raise RuntimeError("Training did not complete the requested update budget.")
        # Save before generating: evaluation can always be repeated from this artifact.
        trainer.save_model(str(folder / "adapter"))
        tokenizer.save_pretrained(str(folder / "adapter"))
        trainer.model.gradient_checkpointing_disable()
        after = {
            key: generate(
                trainer.model, tokenizer, examples, prompt, cfg.max_new_tokens
            )
            for key, prompt in prompts.items()
        }
        result = {
            "name": name,
            "fingerprint": cfg.fingerprint(),
            "config": asdict(cfg),
            "device": device_name(),
            "base_precision": str(model_dtype()),
            "adapter_precision": "float32",
            "updates": trainer.state.global_step,
            "initial_validation_loss": initial_loss,
            "final_validation_loss": final_loss,
            "trainable_parameters": sum(
                p.numel() for p in trainer.model.parameters() if p.requires_grad
            ),
            "elapsed_seconds": time.monotonic() - started,
            "logs": trainer.state.log_history,
            "before": before,
            "after": after,
        }
        write_json(result_path, result)
        return result
    except Exception as error:
        write_json(
            folder / "failure.json",
            {"type": type(error).__name__, "message": str(error)},
        )
        raise
    finally:
        if trainer is not None:
            trainer.accelerator.free_memory()
        del trainer, model
        clear_memory()
