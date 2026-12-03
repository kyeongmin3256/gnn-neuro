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

RUNS_FULL="${RUNS_FULL:-outputs/runs_full_rerun}"
RUNS_PRUNED="${RUNS_PRUNED:-outputs/runs_pruned_rerun}"
RUNS_RANDOM="${RUNS_RANDOM:-outputs/runs_random_rerun}"
OUT_JSON="${OUT_JSON:-outputs/significance_drug_to_dis_bootstrap_rerun.json}"

python -u scripts/significance_drug_to_dis.py --n-boot 1000 \
  --graph-full outputs/graph_full/kg_index.pt \
  --graph-pruned outputs/graph_pruned/kg_index.pt \
  --graph-random outputs/graph_random_matched/kg_index.pt \
  --runs-full "$RUNS_FULL" \
  --runs-pruned "$RUNS_PRUNED" \
  --runs-random "$RUNS_RANDOM" \
  --out "$OUT_JSON"

echo "Wrote $OUT_JSON"
echo done
