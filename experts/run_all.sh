#!/usr/bin/env bash
# Refit the expert models with hold-one-chromosome-out cross-validation, write their score tables and compare them
# with the shipped ones (CPU only; about 20 CPU-minutes, spread over the cores).
set -euo pipefail
cd "$(dirname "$0")/.."

python3 experts/comparators/train.py                  # -> experts/comparators/results/predictions_<stem>.tsv
python3 experts/comparators/export_scores.py --check  # -> experts/comparators/results/<stem>-<model>-hoco.scores.tsv.gz
