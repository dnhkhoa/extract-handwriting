#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$(pwd)/training/src"

python -m htr_training.evaluate_checkpoint --config training/configs/trocr_finetune.yaml --checkpoint training/checkpoints/trocr/best
