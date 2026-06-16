#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$(pwd)/training/src"

python -m htr_training.split_dataset --config training/configs/dataset.yaml
python -m htr_training.train_trocr --config training/configs/trocr_finetune.yaml
