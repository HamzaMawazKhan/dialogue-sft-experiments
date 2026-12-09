# Dialogue SFT experiments

Code accompanying Hamza Mawaz Khan's two dialogue-summarization posts.

- [Hyperparameter experiments](docs/hyperparameters.md): six comparisons, ten unique runs, 250 updates each, before/after ROUGE evaluation.
- [Data curation and attribution](docs/curation.md): matched original versus source-checked targets, 50 updates, checkpoint selection and semantic review.

## Install

Use Python 3.11 and `uv sync --locked`. The reported runs used an Apple M4 Max. The original suite supports MPS, CUDA and CPU; the attribution scripts require MPS. Model downloads and training require substantial memory and time. No model weights are included.

## Recreate the published figures without training

```sh
uv run python scripts/plot_curation.py
uv run sft-lab plots --root evidence/hyperparameters
```

## Run the original experiments

```sh
uv run sft-lab doctor
uv run sft-lab smoke --root results/smoke
uv run sft-lab all --root results/full
uv run pytest -q
```

The notebook `learn_sft_refactored.ipynb` provides a readable entry point. Start with the smoke run before launching the full suite.

## Evidence and provenance

`evidence/` contains recorded training logs, aggregate metrics, checkpoint scores and selected-model judgments. Chart regeneration reads these recorded results; it does not fabricate outputs or train models. The curation data in `results/` contains only explicitly selected training/development inputs. The fresh reserve/test set is not distributed.

Dataset: [DialogSum](https://github.com/cylnlp/dialogsum), accessed through [knkarthick/dialogsum](https://huggingface.co/datasets/knkarthick/dialogsum). Dataset material remains subject to its upstream terms. Source IDs are retained. Rewritten targets and semantic judgments were produced by an AI assistant checking the source dialogue, not independent human annotators. These single-seed results are exploratory; repeated validation use can overfit selection.

The curation post reports a failed reliability intervention, not a successful new model. Its selected original/curated checkpoints have 20/32 attribution-error summaries on 100 validation conversations. Their fresh-test comparison has not been performed.
