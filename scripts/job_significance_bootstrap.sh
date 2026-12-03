#!/bin/bash
#SBATCH --job-name=gnn-boot-sig
#SBATCH --partition=hopperhour
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/local/scratch/kkim636/gnn-neuro/outputs/logs/%x_%j.out
#SBATCH --error=/local/scratch/kkim636/gnn-neuro/outputs/logs/%x_%j.err

set -euo pipefail
source /local/scratch/kkim636/miniconda3/etc/profile.d/conda.sh
conda activate /local/scratch/kkim636/envs/gnn-neuro
cd /local/scratch/kkim636/gnn-neuro
mkdir -p outputs/logs

which python
python -u scripts/significance_drug_to_dis.py --n-boot 1000

echo done
