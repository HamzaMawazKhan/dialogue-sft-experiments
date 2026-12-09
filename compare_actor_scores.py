"""Paired uncertainty for frozen source-reviewed checkpoint comparisons.

Intervals describe conversation sampling conditional on this reviewer and seed;
they do not include annotation uncertainty or training randomness.
"""
import math

import numpy as np


def paired_comparison(candidate, baseline, seed=42, bootstrap_samples=10000):
    candidate_cases = candidate["cases"]
    baseline_cases = baseline["cases"]
    assert [row["source_id"] for row in candidate_cases] == [row["source_id"] for row in baseline_cases]
    count = len(candidate_cases)
    assert count
    sample_indices = np.random.default_rng(seed).integers(0, count, (bootstrap_samples, count))
    result = {
        "candidate": candidate["id"], "baseline": baseline["id"], "n": count,
        "difference_direction": "candidate minus baseline, percentage points",
        "limitations": "Conditional on one AI reviewer and one training seed; validation estimates are affected by checkpoint selection.",
        "metrics": {},
    }
    for metric in ("clear_error", "coverage", "error_free_coverage", "other_factual_error", "uncertain"):
        new = np.array([row[metric] for row in candidate_cases], dtype=float)
        old = np.array([row[metric] for row in baseline_cases], dtype=float)
        differences = new - old
        interval = np.percentile(differences[sample_indices].mean(axis=1) * 100, [2.5, 97.5])
        result["metrics"][metric] = {
            "candidate_percent": float(new.mean() * 100),
            "baseline_percent": float(old.mean() * 100),
            "difference_pp": float(differences.mean() * 100),
            "paired_bootstrap_95_percent_interval_pp": interval.tolist(),
        }
    new_errors = np.array([row["clear_error"] for row in candidate_cases])
    old_errors = np.array([row["clear_error"] for row in baseline_cases])
    introduced = int((new_errors & ~old_errors).sum())
    fixed = int((~new_errors & old_errors).sum())
    discordant = introduced + fixed
    p_value = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(introduced, fixed) + 1))
                  / 2 ** discordant) if discordant else 1.
    result["speaker_error_pairs"] = {
        "introduced": introduced, "fixed": fixed,
        "both": int((new_errors & old_errors).sum()),
        "neither_clear_error": int((~new_errors & ~old_errors).sum()),
        "exact_mcnemar_two_sided_p": p_value,
    }
    return result
