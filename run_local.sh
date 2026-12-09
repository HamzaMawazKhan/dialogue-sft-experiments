#!/bin/sh
# Use project-local caches and avoid reading a personal Hugging Face token.
set -eu
cd "$(dirname "$0")"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export TOKENIZERS_PARALLELISM=false
exec .venv/bin/python -u -m sft_lab.cli "$@"
