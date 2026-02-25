"""Retrieval metrics aligned with the paper protocol."""

from __future__ import annotations

import numpy as np


def recall_at_k(relevance: np.ndarray, k: int) -> float:
    """Fraction of queries with at least one correct reference in the top-k."""
    if relevance.shape[0] == 0:
        return 0.0
    return float(np.mean(np.any(relevance[:, :k], axis=1)))


def mean_reciprocal_rank(relevance: np.ndarray) -> float:
    """Mean of the reciprocal rank of the first correct reference per query."""
    if relevance.shape[0] == 0:
        return 0.0

    scores = []
    for row in relevance:
        idx = np.flatnonzero(row)
        if idx.size == 0:
            scores.append(0.0)
        else:
            scores.append(1.0 / float(idx[0] + 1))
    return float(np.mean(scores))


def ndcg_at_k(relevance: np.ndarray, k: int) -> float:
    """Normalised Discounted Cumulative Gain truncated at position k."""
    if relevance.shape[0] == 0:
        return 0.0

    relevance_k = relevance[:, :k].astype(np.float32)
    denom = np.log2(np.arange(2, k + 2, dtype=np.float32))

    dcg = np.sum(relevance_k / denom[None, :], axis=1)

    idcg = []
    for row in relevance:
        n_rel = int(np.sum(row))
        ideal_hits = min(n_rel, k)
        if ideal_hits == 0:
            idcg.append(0.0)
            continue
        ideal = np.sum(np.ones(ideal_hits, dtype=np.float32) / denom[:ideal_hits])
        idcg.append(float(ideal))

    idcg_arr = np.asarray(idcg, dtype=np.float32)
    ndcg = np.divide(dcg, idcg_arr, out=np.zeros_like(dcg), where=idcg_arr > 0)
    return float(np.mean(ndcg))


def domain_separation_score(
    field_embeddings: np.ndarray,
    field_labels: list[str],
    ref_embeddings: np.ndarray,
    ref_labels: list[str],
) -> float:
    """Compute DSS from the paper (lower is better)."""

    classes = sorted(set(field_labels) & set(ref_labels))
    if not classes:
        return 0.0

    dss_terms = []
    for cls in classes:
        f_idx = [i for i, c in enumerate(field_labels) if c == cls]
        r_idx = [i for i, c in enumerate(ref_labels) if c == cls]

        if len(f_idx) < 2 or len(r_idx) < 2:
            continue

        f = field_embeddings[f_idx]
        r = ref_embeddings[r_idx]

        inter = np.linalg.norm(f[:, None, :] - r[None, :, :], axis=2).mean()

        f_intra = np.linalg.norm(f[:, None, :] - f[None, :, :], axis=2)
        r_intra = np.linalg.norm(r[:, None, :] - r[None, :, :], axis=2)
        intra = 0.5 * (f_intra.mean() + r_intra.mean())

        if intra > 0:
            dss_terms.append(float(inter / intra))

    if not dss_terms:
        return 0.0
    return float(np.mean(dss_terms))


def summarize_retrieval_metrics(relevance: np.ndarray, topk: list[int]) -> dict[str, float]:
    """Aggregate R@K, MRR, and NDCG@10 into a single metrics dictionary."""
    metrics = {
        "MRR": mean_reciprocal_rank(relevance),
        "NDCG@10": ndcg_at_k(relevance, k=10),
    }

    for k in topk:
        metrics[f"R@{k}"] = recall_at_k(relevance, k=k)

    return metrics
