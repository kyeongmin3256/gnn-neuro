#!/usr/bin/env python3
"""Paired bootstrap over test positives for drug→79-disease ranking.

No retraining. Aligns test (drug, disease) pairs by entity string id across
graph conditions, then bootstraps paired metric differences.

Comparisons (per model):
  - pruned - full
  - pruned - random_matched

Metrics: MRR, Hits@1/3/10, and per-positive AP proxy (1/rank; equals
query AP when a query has a single positive).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnn_neuro.data.seeds import load_seed_config, resolve_seed_ids
from gnn_neuro.data.tensorize import KnowledgeGraphIndex
from gnn_neuro.eval.metrics import per_positive_ranks_drug_to_diseases
from gnn_neuro.models.rgcn import RGCNLinkPredictor
from gnn_neuro.models.rotate import RotatE
from gnn_neuro.train.train_rgcn import build_rgcn_mp_edges


def _device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def load_kg(path: Path) -> KnowledgeGraphIndex:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return KnowledgeGraphIndex(
        entity2id=blob["entity2id"],
        id2entity=blob["id2entity"],
        relation2id=blob["relation2id"],
        id2relation=blob["id2relation"],
        node_labels=blob["node_labels"],
        drug_ids=blob["drug_ids"],
        disease_ids=blob["disease_ids"],
        triples=blob["triples"],
        clinical=blob["clinical"],
    )


def seed_disease_entity_ids(kg: KnowledgeGraphIndex, cfg: dict) -> list[int]:
    seed_cfg = load_seed_config(ROOT / cfg["seeds_config"])
    seeds = resolve_seed_ids(seed_cfg, ROOT)
    return [kg.entity2id[d] for d in sorted(seeds["diseases"]) if d in kg.entity2id]


def rotate_ranks(kg, ckpt: Path, disease_cands: list[int], cfg: dict, device: torch.device, relation: str):
    mcfg = cfg["model"]["rotate"]
    dim = int(cfg["model"].get("dim", mcfg.get("dim", 128)))
    model = RotatE(kg.num_entities, kg.num_relations, dim=dim, margin=float(mcfg.get("margin", 9.0)))
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model = model.to(device).eval()
    test = kg.clinical["test"][relation].to(device)
    train = kg.clinical["train"][relation].to(device)
    val = kg.clinical["val"][relation].to(device)
    parts = [t for t in (train, val, test) if t.numel()]
    filt = torch.cat(parts, dim=0) if parts else test

    def score_fn(h, r, t):
        return model.score(h, r, t)

    return per_positive_ranks_drug_to_diseases(
        score_fn,
        test,
        disease_cands,
        filtered_triples=filt,
        device=device,
        id2entity=kg.id2entity,
    )


def rgcn_ranks(kg, ckpt: Path, disease_cands: list[int], cfg: dict, device: torch.device, relation: str):
    mcfg = cfg["model"]["rgcn"]
    dim = int(mcfg.get("hidden_dim", cfg["model"].get("dim", 128)))
    model = RGCNLinkPredictor(
        kg.num_entities,
        kg.num_relations,
        dim=dim,
        num_layers=int(mcfg.get("num_layers", 2)),
        dropout=float(mcfg.get("dropout", 0.2)),
    )
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model = model.to(device).eval()
    exclude_mp = bool(mcfg.get("exclude_clinical_from_mp", True))
    edge_index_per_rel = build_rgcn_mp_edges(kg, exclude_clinical_from_mp=exclude_mp)
    with torch.no_grad():
        ent = model.encode(edge_index_per_rel)

    test = kg.clinical["test"][relation].to(device)
    train = kg.clinical["train"][relation].to(device)
    val = kg.clinical["val"][relation].to(device)
    parts = [t for t in (train, val, test) if t.numel()]
    filt = torch.cat(parts, dim=0) if parts else test

    def score_fn(h, r, t):
        return model.decoder.score(h, r, t, ent)

    return per_positive_ranks_drug_to_diseases(
        score_fn,
        test,
        disease_cands,
        filtered_triples=filt,
        device=device,
        id2entity=kg.id2entity,
    )


def paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int,
    seed: int,
    *,
    alternative: str = "two-sided",
) -> dict:
    """Bootstrap paired differences delta = a - b over aligned examples."""
    d = a - b
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    n = len(d)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = d[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    if alternative == "greater":  # H1: mean(a-b) > 0
        p = float((boots <= 0).mean())
    elif alternative == "less":
        p = float((boots >= 0).mean())
    else:
        p = 2.0 * min(float((boots >= 0).mean()), float((boots <= 0).mean()))
        p = min(p, 1.0)
    return {
        "n_paired": int(n),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta_a_minus_b": float(d.mean()),
        "ci95": [float(lo), float(hi)],
        "bootstrap_p": float(p),
        "alternative": alternative,
    }


def align(rows_a, rows_b):
    mb = {(d, t): r for d, t, r in rows_b}
    keys, ra, rb = [], [], []
    for d, t, r in rows_a:
        if (d, t) in mb:
            keys.append((d, t))
            ra.append(r)
            rb.append(mb[(d, t)])
    return keys, np.asarray(ra, dtype=np.float64), np.asarray(rb, dtype=np.float64)


def summarize_pair(name: str, ranks_a: np.ndarray, ranks_b: np.ndarray, n_boot: int, seed: int) -> dict:
    # a = pruned (or better condition), b = baseline/control
    rr_a, rr_b = 1.0 / ranks_a, 1.0 / ranks_b
    out = {"comparison": name, "n_paired": int(len(ranks_a))}
    out["mrr"] = paired_bootstrap(rr_a, rr_b, n_boot, seed, alternative="greater")
    # per-positive AP proxy (exact query AP if one positive per query)
    out["auprc_proxy_1_over_rank"] = paired_bootstrap(rr_a, rr_b, n_boot, seed + 1, alternative="greater")
    for k, offset in ((1, 2), (3, 3), (10, 4)):
        ha = (ranks_a <= k).astype(np.float64)
        hb = (ranks_b <= k).astype(np.float64)
        out[f"hits@{k}"] = paired_bootstrap(ha, hb, n_boot, seed + offset, alternative="greater")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--graph-full", default="outputs/graph_full/kg_index.pt")
    parser.add_argument("--graph-pruned", default="outputs/graph_pruned/kg_index.pt")
    parser.add_argument("--graph-random", default="outputs/graph_random_matched/kg_index.pt")
    parser.add_argument("--runs-full", default="outputs/runs_full_shared")
    parser.add_argument("--runs-pruned", default="outputs/runs_pruned_shared")
    parser.add_argument("--runs-random", default="outputs/runs_random_matched")
    parser.add_argument("--relation", default="INDICATION")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="outputs/significance_drug_to_dis_bootstrap.json")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    device = _device(cfg.get("device", "auto"))

    kg_full = load_kg(ROOT / args.graph_full)
    kg_pruned = load_kg(ROOT / args.graph_pruned)
    kg_rand = load_kg(ROOT / args.graph_random)
    c_full = seed_disease_entity_ids(kg_full, cfg)
    c_pruned = seed_disease_entity_ids(kg_pruned, cfg)
    c_rand = seed_disease_entity_ids(kg_rand, cfg)
    print(
        f"device={device} n_cands full={len(c_full)} pruned={len(c_pruned)} random={len(c_rand)}"
    )

    results: dict = {
        "method": "paired_bootstrap_over_aligned_test_positives",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "note": (
            "delta = condition_a - condition_b; alternative=greater tests whether a beats b. "
            "auprc_proxy_1_over_rank uses 1/rank per positive (equals AP for single-positive queries)."
        ),
        "models": {},
    }

    for model_name, rank_fn in (("rotate", rotate_ranks), ("rgcn", rgcn_ranks)):
        print(f"=== {model_name} ===")
        full_rows = rank_fn(
            kg_full, ROOT / args.runs_full / f"{model_name}_{args.relation}.pt", c_full, cfg, device, args.relation
        )
        pruned_rows = rank_fn(
            kg_pruned,
            ROOT / args.runs_pruned / f"{model_name}_{args.relation}.pt",
            c_pruned,
            cfg,
            device,
            args.relation,
        )
        rand_rows = rank_fn(
            kg_rand,
            ROOT / args.runs_random / f"{model_name}_{args.relation}.pt",
            c_rand,
            cfg,
            device,
            args.relation,
        )

        _, p_vs_f_a, p_vs_f_b = align(pruned_rows, full_rows)
        _, p_vs_r_a, p_vs_r_b = align(pruned_rows, rand_rows)
        block = {
            "pruned_minus_full": summarize_pair(
                f"pruned_minus_full_{model_name}", p_vs_f_a, p_vs_f_b, args.n_boot, args.seed
            ),
            "pruned_minus_random": summarize_pair(
                f"pruned_minus_random_{model_name}", p_vs_r_a, p_vs_r_b, args.n_boot, args.seed + 100
            ),
        }
        results["models"][model_name] = block
        print(json.dumps(block, indent=2))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
