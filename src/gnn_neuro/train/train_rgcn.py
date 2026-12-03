"""Train R-GCN + DistMult for indication drug→disease ranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from gnn_neuro.data.tensorize import message_passing_edge_index
from gnn_neuro.eval.metrics import evaluate_disease_to_drugs, evaluate_drug_to_diseases
from gnn_neuro.models.rgcn import RGCNLinkPredictor, sample_edges_per_rel
from gnn_neuro.train.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from gnn_neuro.train.negatives import corrupt_disease_for_drug


CLINICAL_REL_NAMES = ("INDICATION", "CONTRAINDICATION")


def _clinical_relation_ids(kg) -> set[int]:
    return {kg.relation2id[name] for name in CLINICAL_REL_NAMES if name in kg.relation2id}


def build_rgcn_mp_edges(
    kg,
    *,
    exclude_clinical_from_mp: bool = True,
) -> list[torch.Tensor]:
    exclude = _clinical_relation_ids(kg) if exclude_clinical_from_mp else set()
    return message_passing_edge_index(
        kg.triples, kg.num_relations, exclude_relation_ids=exclude
    )


def train_rgcn(
    kg,
    *,
    dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    lr: float = 1e-3,
    batch_size: int = 512,
    num_neg: int = 64,
    epochs: int = 40,
    device: torch.device,
    relation: str = "INDICATION",
    ckpt_dir: str | Path | None = None,
    save_every: int = 5,
    resume: bool = True,
    final_path: str | Path | None = None,
    disease_candidate_ids: list[int] | None = None,
    max_edges_per_rel: int = 150_000,
    exclude_clinical_from_mp: bool = True,
    aux_weight: float = 0.15,
    aux_num_neg: int = 32,
) -> tuple[RGCNLinkPredictor, dict[str, Any]]:
    """Indication-focused R-GCN.

    - Message passing drops INDICATION/CONTRAINDICATION so clinical labels cannot
      leak through the encoder neighborhood.
    - Primary loss corrupts the disease tail over the evaluation disease pool
      (seed diseases when provided).
    - Optional auxiliary DistMult loss on non-clinical graph edges.
    """
    model = RGCNLinkPredictor(
        kg.num_entities, kg.num_relations, dim=dim, num_layers=num_layers, dropout=dropout
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    clinical_ids = _clinical_relation_ids(kg)
    edge_index_per_rel = build_rgcn_mp_edges(
        kg, exclude_clinical_from_mp=exclude_clinical_from_mp
    )
    n_mp = sum(int(e.size(1)) for e in edge_index_per_rel)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_pos = kg.clinical["train"][relation]
    if train_pos.numel() == 0:
        raise RuntimeError(f"No training edges for relation={relation}")

    disease_pool = disease_candidate_ids if disease_candidate_ids is not None else kg.disease_ids
    disease_ids = torch.tensor(disease_pool, dtype=torch.long, device=device)

    # Non-clinical structural edges for optional aux regularization.
    aux_triples = kg.triples
    if clinical_ids and aux_triples.numel():
        keep = torch.ones(aux_triples.size(0), dtype=torch.bool)
        for rid in clinical_ids:
            keep &= aux_triples[:, 1] != rid
        aux_triples = aux_triples[keep]
    aux_triples = aux_triples if aux_triples.numel() else torch.zeros((0, 3), dtype=torch.long)

    loader = DataLoader(
        TensorDataset(train_pos),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    history: list[float] = []
    start_epoch = 1
    prefix = f"rgcn_{relation}"
    ckpt_path_dir = Path(ckpt_dir) if ckpt_dir is not None else None

    if resume and ckpt_path_dir is not None:
        latest = latest_checkpoint(ckpt_path_dir, prefix)
        if latest is not None:
            blob = load_checkpoint(latest, model, opt, map_location=device)
            history = list(blob.get("history") or [])
            start_epoch = int(blob.get("epoch", 0)) + 1

    print(
        f"[rgcn] exclude_clinical_from_mp={exclude_clinical_from_mp} "
        f"mp_edges={n_mp:,} clinical_rel_ids={sorted(clinical_ids)} "
        f"disease_negs={len(disease_pool)} aux_weight={aux_weight} "
        f"max_edges_per_rel={max_edges_per_rel}",
        flush=True,
    )

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for (batch,) in tqdm(loader, desc=f"R-GCN epoch {epoch}/{epochs}", leave=False):
            batch = batch.to(device)
            neg = corrupt_disease_for_drug(batch, disease_ids, num_neg)
            edges = sample_edges_per_rel(edge_index_per_rel, max_edges_per_rel)
            ent = model.encode(edges)
            loss = model.loss(batch, neg, ent=ent)

            if aux_weight > 0 and aux_triples.size(0) > 0:
                aux_bs = min(batch.size(0), aux_triples.size(0))
                ix = torch.randint(0, aux_triples.size(0), (aux_bs,), device="cpu")
                aux_pos = aux_triples[ix].to(device)
                # Corrupt aux tails over all entities (structural links).
                aux_neg = aux_pos.repeat_interleave(aux_num_neg, dim=0).clone()
                aux_neg[:, 2] = torch.randint(
                    0, kg.num_entities, (aux_neg.size(0),), device=device
                )
                loss = loss + aux_weight * model.loss(aux_pos, aux_neg, ent=ent)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * batch.size(0)
            n += batch.size(0)
            del neg, loss, edges, ent
        history.append(total / max(n, 1))
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if ckpt_path_dir is not None and (epoch % save_every == 0 or epoch == epochs):
            save_checkpoint(
                ckpt_path_dir / f"{prefix}_epoch{epoch:03d}.pt",
                model=model,
                optimizer=opt,
                epoch=epoch,
                history=history,
                meta={
                    "relation": relation,
                    "max_edges_per_rel": max_edges_per_rel,
                    "exclude_clinical_from_mp": exclude_clinical_from_mp,
                    "aux_weight": aux_weight,
                },
            )

    if final_path is not None:
        Path(final_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), final_path)
        print(f"[ckpt] final weights saved {final_path}", flush=True)

    metrics = _eval_rgcn(
        model,
        kg,
        edge_index_per_rel,
        relation=relation,
        device=device,
        disease_candidate_ids=disease_candidate_ids,
    )
    return model, {"train_loss": history, "metrics": metrics}


@torch.no_grad()
def _eval_rgcn(
    model: RGCNLinkPredictor,
    kg,
    edge_index_per_rel: list[torch.Tensor],
    *,
    relation: str,
    device: torch.device,
    disease_candidate_ids: list[int] | None = None,
) -> dict[str, Any]:
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    # Full-graph encode under no_grad + chunked MP (no autograd tensors kept).
    ent = model.encode(edge_index_per_rel)
    test = kg.clinical["test"][relation].to(device)
    train = kg.clinical["train"][relation].to(device)
    val = kg.clinical["val"][relation].to(device)
    parts = [t for t in (train, val, test) if t.numel()]
    filt = torch.cat(parts, dim=0) if parts else test
    disease_pool = disease_candidate_ids if disease_candidate_ids is not None else kg.disease_ids

    def score_fn(h, r, t):
        return model.decoder.score(h, r, t, ent)

    d2d = evaluate_disease_to_drugs(
        score_fn, test, kg.drug_ids, filtered_triples=filt, device=device
    )
    drug2dis = evaluate_drug_to_diseases(
        score_fn, test, disease_pool, filtered_triples=filt, device=device
    )
    return {
        "disease_to_drugs": d2d,
        "drug_to_diseases": drug2dis,
        "relation": relation,
        "n_disease_candidates": len(disease_pool),
    }
