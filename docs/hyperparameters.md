# Dialogue SFT lab

This is a refactor of `learn_sft_colab (2).ipynb`. The original notebook is preserved in `source/original.ipynb`; no portfolio files are changed.

The local end-to-end check has been executed on an M4 Max. Apple GPU runs use bfloat16 base weights and float32 LoRA adapters; unsupported devices fall back to float32. Gradient checkpointing, microbatch size 1, and releasing unused GPU cache every 25 updates keep unified-memory pressure down. Entropy/token-accuracy diagnostics are omitted to reduce vocabulary-wide computation; a regression test verifies unchanged NLL loss and gradients.

## Start locally

Use Python 3.11 and the locked environment:

```sh
uv sync --locked
uv run sft-lab doctor
uv run sft-lab smoke --root results/smoke
uv run sft-lab all --root results/full
```

After environment setup, `./run_local.sh all --root results/full` also sets project-local caches and disables implicit Hugging Face token use.

`all` runs all six experiment pairs, then evaluates the 0.5B and 1.5B models before/after fine-tuning on the same 100 test examples. There are ten unique training runs: the baseline is shared by the loss, prompt, and model-size comparisons. Each full run gets 250 optimizer updates. It saves adapters before generating outputs. Completed runs can be reused only when their configuration fingerprint matches; a failed run is recorded explicitly. No fabricated results or silent reduced training budgets.

For the already-created local environment, `.venv/bin/python -m sft_lab.cli ...` is equivalent to `uv run sft-lab ...`.

The readable notebook `learn_sft_refactored.ipynb` calls the same functions and displays saved plots. Its cells contain orchestration and explanations; implementation lives in short modules rather than thousands of duplicated lines.

## Files

| Module | Responsibility |
| --- | --- |
| `config.py` | Immutable experiment settings and comparison pairs |
| `data.py` | Shared nested training data, validation separation, test sampling |
| `training.py` | Fresh model, LoRA, common validation objective, checkpoints |
| `generation.py` | Explicit tokenizer/prompt, deterministic generation, cap detection |
| `evaluation.py` | Saved-adapter reload, ROUGE F1, paired bootstrap intervals |
| `plots.py` | Charts from saved results, no model loads |
| `cli.py` | Commands for smoke, individual runs, all pairs, evaluation, plots |
| `notebook.py` | Notebook helpers that reuse results or launch isolated workers |

## Experimental controls

- Every full run uses 250 updates and an effective batch size of 16 (1 × 16). Equal updates do not mean equal compute, especially across model sizes.
- A single precomputed pool contains only examples that fit both model tokenizers and both prompt variants. The 200-row dataset is a subset of the 4,000-row dataset. Targets are not silently truncated.
- Validation loss always uses the original prompt and completion-only labels, even when the training objective includes prompt tokens. Training-objective losses for that pair are shown separately.
- The first 100 eligible validation rows are used for loss; the next five are used for output comparisons. Both inference prompts are tried for each model. Test data is reserved for final ROUGE evaluation.
- Rank comparisons keep `alpha/r = 2`. A larger base model also has a different adapter parameter count at the same rank.
- The one-sentence experiment changes instructions but keeps original reference summaries. Some references have several sentences; this is not a consistently one-sentence supervision dataset.
- Local Apple Silicon runs use native MPS with bfloat16 base weights and fp32 LoRA adapters, not CUDA bitsandbytes. Both model sizes use the same precision. These results should not be pooled with previous T4 QLoRA runs as though precision were unchanged.
- ROUGE is mean per-example F1 × 100. Bootstrap intervals reflect the sampled test examples, not training-seed uncertainty. ROUGE is not a factuality metric. Inspect generated summaries and generation-cap counts.

## Results and recovery

`results/full/<experiment>/` contains configuration, environment versions, progress, trainer checkpoints, the final adapter/tokenizer, and a result JSON with before/after outputs. Model-size runs additionally get `test-rouge-100.json`.

`results/full/plots/` contains all pair comparisons and final ROUGE plots. `suite_status.json` records any failures. The CLI runs each training/evaluation condition in a separate process so Apple GPU caches are released between models. Existing successful runs are skipped on restart; interrupted runs resume the latest trainer checkpoint only after checking configuration and precision. If no checkpoint exists, they restart from the base model.

Run just one experiment or recreate plots:

```sh
uv run sft-lab run --name rank_64 --root results/full
uv run sft-lab evaluate --root results/full --test-size 100
uv run sft-lab plots --root results/full
uv run pytest -q
```

Use a fresh output root when changing training settings. Hardware/runtime failures are reported; the suite continues with independent runs so one failed condition does not erase the other results.

Check the running suite without loading a model:

```sh
.venv/bin/python status.py
```


## Completed local run

All ten unique conditions completed 250 optimizer updates each (2,500 updates total), covering all six pairs. Both model sizes completed before/after generation on the same 100 test examples (400 summaries total). The suite exited successfully with no failed conditions. All eight regression tests passed, and every code cell in `learn_sft_refactored.executed.ipynb` executed without errors.

| Condition | Updates | Initial validation loss | Final validation loss |
| --- | ---: | ---: | ---: |
| all_tokens | 250 | 1.6260 | 1.1242 |
| baseline | 250 | 1.6260 | 1.3264 |
| data_200 | 250 | 1.6260 | 3.1760 |
| data_4000 | 250 | 1.6260 | 1.0430 |
| lr_high | 250 | 1.6260 | 1.8188 |
| lr_low | 250 | 1.6260 | 1.1158 |
| model_1_5b | 250 | 1.5396 | 1.3312 |
| one_sentence | 250 | 1.6260 | 1.3228 |
| rank_4 | 250 | 1.6260 | 1.1105 |
| rank_64 | 250 | 1.6260 | 1.8985 |

Validation loss uses the common original prompt and summary-only labels. Final checkpoints are used throughout; these are not best-validation checkpoints.

| Model | Stage | ROUGE-1 | ROUGE-2 | ROUGE-L | Outputs at token cap |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.5B | before | 23.74 | 5.14 | 17.09 | 23 / 100 |
| 0.5B | after | 39.30 | 12.50 | 30.31 | 0 / 100 |
| 1.5B | before | 25.80 | 6.25 | 19.95 | 0 / 100 |
| 1.5B | after | 42.59 | 15.11 | 33.22 | 0 / 100 |

These are single-seed teaching experiments, not a broad model ranking. Generation used a shared 100-new-token limit; the 0.5B base model reached that limit on 23 examples, so its score includes those capped outputs. Neither fine-tuned model hit the cap.

The baseline and high-learning-rate conditions resumed from update 125 during memory tuning. Optimizer and scheduler checkpoints were restored. This version of Transformers does not save the Apple GPU random-number-generator state, so resumed dropout trajectories are not guaranteed to match an uninterrupted run bit for bit. All final runs used the same base/adapter precision and effective batch size; earlier abandoned setup trials are preserved separately under `results/interrupted-*`.

To refresh the executed notebook after a completed suite:

```sh
.venv/bin/python execute_notebook.py
```
