"""CLI orchestration. Isolated workers release GPU caches between experiments."""

import argparse
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

from .config import EXPERIMENTS, PAIRS
from .data import prepare_shared_data
from .runtime import environment
from .storage import write_json
from .training import run_experiment
from .evaluation import evaluate_run
from .plots import plot_pair, plot_rouge


def run_worker(command, name, root, test_size=100):
    """A process per model prevents Metal graph caches accumulating across runs."""
    command_line = [
        sys.executable,
        "-u",
        "-m",
        "sft_lab.cli",
        command,
        "--name",
        name,
        "--root",
        str(root.resolve()),
        "--test-size",
        str(test_size),
    ]
    print(f"WORKER {command}: {name}", flush=True)
    return subprocess.run(command_line, check=False).returncode


def render_available_plots(root, test_size):
    for pair, names in PAIRS.items():
        if all((root / name / "result.json").exists() for name in names):
            plot_pair(pair, root)
    if all(
        (root / name / f"test-rouge-{test_size}.json").exists()
        for name in ("baseline", "model_1_5b")
    ):
        plot_rouge(root, test_size)


def run_suite(root, test_size, train=True):
    failures = {}
    if train:
        prepare_shared_data(root)
        for name in EXPERIMENTS:
            code = run_worker("run", name, root)
            if code:
                failures[name] = (
                    f"Worker exited with status {code}; inspect its log/failure.json."
                )
            write_json(
                root / "suite_status.json",
                {
                    "phase": "training",
                    "last_run": name,
                    "failures": failures,
                },
            )
            render_available_plots(root, test_size)
    for name in ("baseline", "model_1_5b"):
        if not (root / name / "result.json").exists():
            failures[f"evaluation:{name}"] = "Training result is missing."
            continue
        write_json(
            root / "suite_status.json",
            {
                "phase": "test_evaluation",
                "last_run": name,
                "failures": failures,
            },
        )
        if run_worker("score", name, root, test_size):
            failures[f"evaluation:{name}"] = (
                "Evaluation worker failed; inspect its log."
            )
    render_available_plots(root, test_size)
    write_json(
        root / "suite_status.json",
        {
            "phase": "complete" if not failures else "finished_with_failures",
            "failures": failures,
        },
    )
    if failures:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["doctor", "smoke", "run", "all", "evaluate", "score", "plots"],
    )
    parser.add_argument("--root", type=Path, default=Path("results/full"))
    parser.add_argument("--name", choices=list(EXPERIMENTS), default="baseline")
    parser.add_argument("--test-size", type=int, default=100)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.command == "doctor":
        print(environment(), flush=True)
    elif args.command == "smoke":
        shared = prepare_shared_data(args.root, max_length=256)
        cfg = replace(
            EXPERIMENTS["baseline"],
            train_size=16,
            updates=2,
            max_length=256,
            batch_size=1,
            accumulation_steps=1,
            validation_size=2,
            generation_size=1,
            max_new_tokens=12,
            eval_steps=1,
        )
        result = run_experiment("baseline", cfg, args.root, shared)
        print(
            f"Smoke passed: {result['updates']} updates; validation={result['final_validation_loss']:.4f}",
            flush=True,
        )
        evaluate_run("baseline", args.root, count=2)
    elif args.command == "run":
        shared = prepare_shared_data(args.root)
        print(f"START {args.name}", flush=True)
        result = run_experiment(args.name, EXPERIMENTS[args.name], args.root, shared)
        print(f"DONE {args.name}: {result['final_validation_loss']:.4f}", flush=True)
    elif args.command == "all":
        run_suite(args.root, args.test_size)
    elif args.command == "evaluate":
        run_suite(args.root, args.test_size, train=False)
    elif args.command == "score":
        evaluate_run(args.name, args.root, args.test_size)
    elif args.command == "plots":
        render_available_plots(args.root, args.test_size)


if __name__ == "__main__":
    main()
