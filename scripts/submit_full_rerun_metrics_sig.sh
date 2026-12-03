#!/bin/bash
# Full model retrain on existing shared graphs (seed/split unchanged), then
# 79-disease eval metrics + paired bootstrap significance.
#
# Keeps:
#   outputs/graph_full, outputs/graph_pruned, outputs/graph_random_matched
#   (shared 90/5/5 split, seed=42 from prepare_comparison / prepare_random_matched)
#
# Writes new run dirs (does not overwrite old shared ckpts):
#   outputs/runs_{full,pruned,random}_rerun
#
# Usage:
#   cd /local/scratch/kkim636/gnn-neuro && git pull && bash scripts/submit_full_rerun_metrics_sig.sh
set -euo pipefail
cd /local/scratch/kkim636/gnn-neuro
mkdir -p outputs/logs
chmod +x scripts/job_train.sh scripts/job_eval_only.sh scripts/job_significance_bootstrap.sh

for g in outputs/graph_full/kg_index.pt outputs/graph_pruned/kg_index.pt outputs/graph_random_matched/kg_index.pt; do
  if [[ ! -f "$g" ]]; then
    echo "missing $g — run prepare_comparison + prepare_random_matched first" >&2
    exit 1
  fi
done

echo "=== split check (should be shared / seed 42) ==="
python - <<'PY'
import json
from pathlib import Path
for name in ["graph_full","graph_pruned","graph_random_matched"]:
    p = Path("outputs")/name/"stats.json"
    if p.exists():
        d=json.loads(p.read_text())
        print(name, d.get("split"), "seed_counts", d.get("seed_counts"))
    else:
        print(name, "no stats.json")
PY

PRUNED=$(sbatch --parsable --job-name=gnn-rerun-pruned \
  --export=ALL,GRAPH=outputs/graph_pruned/kg_index.pt,OUT=outputs/runs_pruned_rerun,MODEL=both,RELATION=INDICATION,NO_RESUME=1 \
  scripts/job_train.sh)
echo "train pruned both = $PRUNED"

FULL=$(sbatch --parsable --job-name=gnn-rerun-full \
  --dependency=afterok:"$PRUNED" \
  --export=ALL,GRAPH=outputs/graph_full/kg_index.pt,OUT=outputs/runs_full_rerun,MODEL=both,RELATION=INDICATION,NO_RESUME=1 \
  scripts/job_train.sh)
echo "train full both = $FULL"

RAND=$(sbatch --parsable --job-name=gnn-rerun-rand \
  --dependency=afterok:"$FULL" \
  --export=ALL,GRAPH=outputs/graph_random_matched/kg_index.pt,OUT=outputs/runs_random_rerun,MODEL=both,RELATION=INDICATION,NO_RESUME=1 \
  scripts/job_train.sh)
echo "train random both = $RAND"

EVAL_P=$(sbatch --parsable --job-name=gnn-eval-pruned-rerun \
  --dependency=afterok:"$RAND" \
  --export=ALL,GRAPH=outputs/graph_pruned/kg_index.pt,RUNS=outputs/runs_pruned_rerun,OUT_NAME=metrics_INDICATION_seed_diseases.json,MODEL=both \
  scripts/job_eval_only.sh)
echo "eval pruned = $EVAL_P"

EVAL_F=$(sbatch --parsable --job-name=gnn-eval-full-rerun \
  --dependency=afterok:"$EVAL_P" \
  --export=ALL,GRAPH=outputs/graph_full/kg_index.pt,RUNS=outputs/runs_full_rerun,OUT_NAME=metrics_INDICATION_seed_diseases.json,MODEL=both \
  scripts/job_eval_only.sh)
echo "eval full = $EVAL_F"

EVAL_R=$(sbatch --parsable --job-name=gnn-eval-rand-rerun \
  --dependency=afterok:"$EVAL_F" \
  --export=ALL,GRAPH=outputs/graph_random_matched/kg_index.pt,RUNS=outputs/runs_random_rerun,OUT_NAME=metrics_INDICATION_seed_diseases.json,MODEL=both \
  scripts/job_eval_only.sh)
echo "eval random = $EVAL_R"

BOOT=$(sbatch --parsable --job-name=gnn-boot-rerun \
  --dependency=afterok:"$EVAL_R" \
  --export=ALL,RUNS_FULL=outputs/runs_full_rerun,RUNS_PRUNED=outputs/runs_pruned_rerun,RUNS_RANDOM=outputs/runs_random_rerun,OUT_JSON=outputs/significance_drug_to_dis_bootstrap_rerun.json \
  scripts/job_significance_bootstrap.sh)
echo "bootstrap = $BOOT"

squeue -u kkim636
echo "When done:"
echo "  metrics: outputs/runs_*/rerun/metrics_INDICATION_seed_diseases.json  (paths: runs_{pruned,full,random}_rerun)"
echo "  significance: outputs/significance_drug_to_dis_bootstrap_rerun.json"
