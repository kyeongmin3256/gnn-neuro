#!/bin/bash
#SBATCH --job-name=gnn-boot-rgcnind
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

stage() {
  local src_rotate="$1" src_rgcn="$2" dest="$3"
  mkdir -p "$dest"
  ln -sfn "$(pwd)/$src_rotate/rotate_INDICATION.pt" "$dest/rotate_INDICATION.pt"
  ln -sfn "$(pwd)/$src_rgcn/rgcn_INDICATION.pt" "$dest/rgcn_INDICATION.pt"
}

stage outputs/runs_full_shared outputs/runs_full_rgcn_ind outputs/runs_full_bootmix
stage outputs/runs_pruned_shared outputs/runs_pruned_rgcn_ind outputs/runs_pruned_bootmix
stage outputs/runs_random_matched outputs/runs_random_rgcn_ind outputs/runs_random_bootmix

python -u scripts/significance_drug_to_dis.py --n-boot 1000 \
  --runs-full outputs/runs_full_bootmix \
  --runs-pruned outputs/runs_pruned_bootmix \
  --runs-random outputs/runs_random_bootmix \
  --out outputs/significance_drug_to_dis_bootstrap_rgcn_ind.json

echo done
