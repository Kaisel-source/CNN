#!/bin/bash
#SBATCH --job-name=unet-train-jimmy
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=mesonet
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=200G
#SBATCH --time=96:00:00
#SBATCH --account=m26043

set -euo pipefail

# Variables locales (chemins adaptés a cet environnement)
CONDA_ENV_PYTHON="${HOME}/.conda/envs/deep/bin/python"
REPO_DIR="${HOME}/Document/CNN"

cd "${REPO_DIR}"
mkdir -p logs

# Bloc d'execution personnalise: dataset local m26043 + hyperparametres entraines en batch.
"${CONDA_ENV_PYTHON}" run.py