"""Checks for the experimental controls and evaluation behavior."""

from dataclasses import replace
import pytest
import torch
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
from sft_lab.config import EXPERIMENTS, PAIRS, BASE
from sft_lab.data import conversation, datasets_for_run
from sft_lab.evaluation import score_outputs, paired_gains
from sft_lab.training import CommonValidationTrainer
from sft_lab.storage import write_json, read_json


def test_pairs_have_equal_update_budgets_and_batches():
    for names in PAIRS.values():
        configs = [EXPERIMENTS[name] for name in names]
        assert {c.updates for c in configs} == {250}
        assert {c.batch_size * c.accumulation_steps for c in configs} == {16}
    assert EXPERIMENTS["rank_4"].alpha / 4 == EXPERIMENTS["rank_64"].alpha / 64


def test_data_sizes_are_nested_and_generation_never_uses_test():
    rows = [
        {"dialogue": f"dialogue {i}", "summary": f"summary {i}", "source_index": i}
        for i in range(4000)
    ]
    shared = {"train": rows, "validation": rows[:200]}
    small, val, generation = datasets_for_run(shared, EXPERIMENTS["data_200"])
    large, _, _ = datasets_for_run(shared, EXPERIMENTS["data_4000"])
    assert list(small) == list(large.select(range(200)))
    assert len(val) == 100 and generation[0]["source_index"] == 100
    _, prompt_val, _ = datasets_for_run(shared, EXPERIMENTS["one_sentence"])
    assert list(val) == list(prompt_val)


def test_collator_masks_prompt_and_restores_training_setting(monkeypatch):
    sample = {"input_ids": [1, 2, 3, 4], "completion_mask": [0, 0, 1, 1]}
    training_collator = DataCollatorForLanguageModeling(
        pad_token_id=0, completion_only_loss=False
    )
    trainer = object.__new__(CommonValidationTrainer)
    trainer.data_collator = training_collator

    def fake_eval_dataloader(self, dataset=None):
        return self.data_collator([sample])

    monkeypatch.setattr("trl.SFTTrainer.get_eval_dataloader", fake_eval_dataloader)
    batch = trainer.get_eval_dataloader()
    assert batch["labels"].tolist() == [[-100, -100, 3, 4]]
    assert trainer.data_collator is training_collator
    assert trainer.data_collator.completion_only_loss is False
    assert training_collator([sample])["labels"].tolist() == [[1, 2, 3, 4]]


def test_rouge_and_paired_difference():
    perfect = score_outputs(
        [{"reference": "A cat sleeps.", "prediction": "A cat sleeps.", "capped": False}]
    )
    assert perfect["means"]["rougeL"] == pytest.approx(100)
    gains = paired_gains(perfect["per_example"], perfect["per_example"])
    assert gains["rougeL"] == {"gain": 0, "low": 0, "high": 0}


def test_nonfinite_results_are_not_serialized(tmp_path):
    with pytest.raises(ValueError):
        write_json(tmp_path / "bad.json", {"loss": float("nan")})
    assert not (tmp_path / "bad.json").exists()


def test_configuration_fingerprint_changes_with_budget():
    assert BASE.fingerprint() != replace(BASE, updates=2).fingerprint()


def test_fast_loss_matches_trl_loss_and_gradients(tmp_path):
    """Dropping entropy/accuracy diagnostics must not change NLL or gradients."""
    import copy
    from datasets import Dataset
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from trl import SFTTrainer, SFTConfig

    backend = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "a": 3, "b": 4}, unk_token="[UNK]"
        )
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
    )
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=5,
            n_layer=1,
            n_head=1,
            n_embd=8,
            resid_pdrop=0,
            embd_pdrop=0,
            attn_pdrop=0,
        )
    )
    rows = Dataset.from_list(
        [{"input_ids": [3, 4, 3, 2], "completion_mask": [0, 0, 1, 1]}]
    )
    args = SFTConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        fp16=False,
        report_to="none",
        max_length=16,
        completion_only_loss=True,
    )
    reference = SFTTrainer(
        model=copy.deepcopy(model),
        args=args,
        train_dataset=rows,
        processing_class=tokenizer,
    )
    fast = CommonValidationTrainer(
        model=copy.deepcopy(model),
        args=args,
        train_dataset=rows,
        processing_class=tokenizer,
    )
    loss_a = reference.compute_loss(
        reference.model, reference.data_collator(list(rows))
    )
    loss_b = fast.compute_loss(fast.model, fast.data_collator(list(rows)))
    torch.testing.assert_close(loss_a, loss_b)
    loss_a.backward()
    loss_b.backward()
    for a, b in zip(reference.model.parameters(), fast.model.parameters()):
        torch.testing.assert_close(a.grad, b.grad)


def test_worker_uses_current_python_and_requested_test_count(tmp_path, monkeypatch):
    import subprocess
    import sys
    from sft_lab.cli import run_worker

    captured = {}

    def fake_run(command, check):
        captured["command"] = command
        assert check is False
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert run_worker("score", "model_1_5b", tmp_path, 100) == 0
    command = captured["command"]
    assert command[0] == sys.executable
    assert command[command.index("--test-size") + 1] == "100"
    assert command[command.index("--root") + 1] == str(tmp_path.resolve())
