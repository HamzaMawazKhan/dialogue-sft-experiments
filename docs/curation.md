# Data curation and speaker attribution

This package preserves the completed v5 experiment discussed in the second blog post. Later experimental rounds are not represented as completed results here.

## Data and controls

The original and curated arms share 200 source conversations and their order. Each source has a direct and consistently speaker-swapped view (400 rows per arm). Curated summaries preserve source actors, key facts, modality and outcomes. The original source, original target, rewritten target, source-check notes and dialogue hashes are retained in the prepared JSON files.

Training: fresh Qwen2.5-1.5B-Instruct, seed 42, 50 updates, LoRA rank 16 / alpha 32 / dropout .05, learning rate 5e-5, cosine schedule, batch 1 with 16 accumulation steps, summary-only loss, eager attention. Both arms use the same 20-example development set with original-style targets. Equal updates do not imply equal target-token exposure.

## Retrain the published pair

From the repository root, after `uv sync --locked`:

```sh
uv run python train_actor_targets.py original-v4
uv run python train_actor_targets.py curated-v5
```

These are the original research training scripts. They validate prepared source hashes and speaker-swapped targets. They save all ten checkpoints per run. Training is MPS-only; the tested platform was Apple Silicon. Do not run these commands against the evidence directory. Downloads and hardware differences can affect reproducibility; exact bitwise agreement is not promised.

## Evaluation and selection

`evaluate_actor_targets.py`, `evaluate_attribution_selection.py`, `review_actor_outputs.py`, `select_actor_checkpoints.py` and `compare_actor_scores.py` preserve the research generation/review/selection logic for inspection. The historical orchestration expects additional prior-round artifacts and checkpoints that are not bundled; it is not a standalone one-command replay. Use `scripts/plot_curation.py` for an independently runnable evidence/figure replay without model weights.

Generation is greedy, capped at 256 new tokens, with eager attention and all-tensor integrity checks. All ten checkpoints were screened on 25 conversations. The top three per arm were compared on 100 validation conversations, including the screening subset. Each summary was checked against a source-grounded speaker map and essential facts. Attribution errors, other factual errors and coverage are separate judgments; they are not ROUGE or string-matching scores.

Coverage for a conversation is `(full facts + 0.5 * partial facts) / essential facts`. Selection averages coverage after zeroing a summary's score if it has an attribution error, uncertain attribution or a format failure. It does not zero every other factual error. Ties prefer higher raw coverage, fewer speaker errors, then earlier steps. The original winner is step 25; curated is step 15. Selection was not based on minimum loss.

Recorded validation: original coverage 47.4583%, speaker errors 20/100, other factual errors 43/100; curated coverage 60.2083%, speaker errors 32/100, other factual errors 75/100. The predeclared reliability gate failed. More coverage did not establish better reliability.

`evidence/curation.json` holds exact graph values, logs, source excerpts and paired example outputs. `evidence/selected-judgments.json` holds the selected checkpoints' semantic review records. These are AI-reviewed, single-seed validation findings with repeated adaptive selection, not untouched-test estimates.
