#!/bin/bash
# Replication of the Parkinson's task on ds003490: phase 1 (all extractors), probe, primary test.
#SBATCH --account=def-glatard
#SBATCH --job-name=ds003490
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=checks/%x-%j.out
set -euo pipefail
module load python/3.11
PY=/scratch/ychatel/venv/untrained_eeg/bin/python
export HF_HOME="$PWD/data/pretrained/hf" HF_HUB_OFFLINE=1
$PY scripts/phase1_features.py --config configs/ds003490.yaml
$PY scripts/phase1_probe.py --config configs/ds003490.yaml
OMP_NUM_THREADS=1 $PY scripts/permutation.py --config configs/ds003490.yaml --ensemble --permutations 10000
