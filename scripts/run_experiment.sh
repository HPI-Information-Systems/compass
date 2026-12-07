#!/usr/bin/env bash
#SBATCH --job-name=misfield-exp
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/runs/slurm-%x-%j.out
#
# Run one experiment on Slurm with the active Python environment. Submit from the
# repo root; arguments are forwarded to run_experiment.py:
#
#   sbatch scripts/run_experiment.sh experiments/config.yaml --notes "grid v1"
#
# Account and partition are not set here: export SBATCH_ACCOUNT and
# SBATCH_PARTITION or pass -A / -p to sbatch. Raha needs more memory (--mem=128G).
set -euo pipefail

# sbatch runs a copy of this script, so use the submit dir, not $0
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
python -u scripts/run_experiment.py "$@"
