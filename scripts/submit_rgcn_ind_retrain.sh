#!/bin/bash
# Retrain indication-focused R-GCN on pruned / full / random, then bootstrap.
set -euo pipefail
cd /local/scratch/kkim636/gnn-neuro
mkdir -p outputs/logs
chmod +x scripts/job_train.sh scripts/job_bootstrap_rgcn_ind.sh scripts/submit_rgcn_ind_retrain.sh

PRUNED=$(sbatch --parsable --job-name=gnn-rgcn-pruned \
  --export=ALL,GRAPH=outputs/graph_pruned/kg_index.pt,OUT=outputs/runs_pruned_rgcn_ind,MODEL=rgcn,RELATION=INDICATION,NO_RESUME=1 \
  scripts/job_train.sh)
echo "pruned rgcn job=$PRUNED"

FULL=$(sbatch --parsable --job-name=gnn-rgcn-full \
  --dependency=afterok:"$PRUNED" \
  --export=ALL,GRAPH=outputs/graph_full/kg_index.pt,OUT=outputs/runs_full_rgcn_ind,MODEL=rgcn,RELATION=INDICATION,NO_RESUME=1 \
  scripts/job_train.sh)
echo "full rgcn job=$FULL"

RAND=$(sbatch --parsable --job-name=gnn-rgcn-rand \
  --dependency=afterok:"$FULL" \
  --export=ALL,GRAPH=outputs/graph_random_matched/kg_index.pt,OUT=outputs/runs_random_rgcn_ind,MODEL=rgcn,RELATION=INDICATION,NO_RESUME=1 \
  scripts/job_train.sh)
echo "random rgcn job=$RAND"

BOOT=$(sbatch --parsable --dependency=afterok:"$RAND" scripts/job_bootstrap_rgcn_ind.sh)
echo "bootstrap job=$BOOT"
squeue -u kkim636
