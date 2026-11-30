"""Full-catalog ranking evaluation (no sampled negatives) with beyond-accuracy metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def rank_of_target(model, users: np.ndarray, targets: np.ndarray, seen: sp.csr_matrix, batch: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Rank (0 = top) of each user's held-out item among all items not already seen, plus top-20 lists."""
    ranks = np.empty(len(users), dtype=np.int64)
    top = None
    for s in range(0, len(users), batch):
        u = users[s : s + batch]
        S = model.scores(u).astype(np.float32)
        rows = seen[u]
        S[rows.nonzero()] = -np.inf
        t = targets[s : s + batch]
        ts = S[np.arange(len(u)), t][:, None]
        ranks[s : s + batch] = (S > ts).sum(1)
        k = min(20, S.shape[1])
        if top is None:
            top = np.empty((len(users), k), dtype=np.int64)
        cand = np.argpartition(-S, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, cand, 1), axis=1, kind="stable")
        top[s : s + batch] = np.take_along_axis(cand, order, 1)
    return ranks, top


def metrics(ranks: np.ndarray, top: np.ndarray, popularity: np.ndarray, categories: np.ndarray, k: int = 10) -> dict:
    hit = ranks < k
    pop_p = popularity / popularity.sum()
    topk = top[:, :k]
    cats = categories[topk]
    ild = np.mean([len(np.unique(c)) / k for c in cats])
    return {
        f"Recall@{k}": float(hit.mean()),
        f"NDCG@{k}": float(np.mean(np.where(hit, 1 / np.log2(ranks + 2), 0))),
        "Recall@20": float((ranks < 20).mean()),
        "MRR": float(np.mean(1 / (ranks + 1))),
        f"Coverage@{k}": float(len(np.unique(topk)) / len(popularity)),
        # Mean self-information of recommended items: higher = less obvious recommendations.
        f"Novelty@{k}": float(np.mean(-np.log2(pop_p[topk] + 1e-12))),
        f"CategoryDiversity@{k}": float(ild),
    }


def evaluate_model(model, split, n_users, n_items, item_features: pd.DataFrame, on: str = "test") -> dict:
    target_df = split.test if on == "test" else split.valid
    seen_parts = [split.train] + ([split.valid] if on == "test" else [])
    seen_df = pd.concat(seen_parts)
    seen = sp.csr_matrix((np.ones(len(seen_df)), (seen_df["user"], seen_df["item"])), shape=(n_users, n_items))
    users = target_df["user"].to_numpy()
    targets = target_df["item"].to_numpy()
    ranks, top = rank_of_target(model, users, targets, seen)
    pop = np.bincount(split.train["item"], minlength=n_items).astype(float) + 1
    out = metrics(ranks, top, pop, item_features["category"].to_numpy())
    cold = np.isin(targets, split.cold_items)
    out["ColdRecall@20"] = float((ranks[cold] < 20).mean()) if cold.any() else float("nan")
    return out
