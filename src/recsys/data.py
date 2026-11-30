"""Synthetic implicit-feedback dataset with latent tastes, popularity skew and side features.

Users and items live in a shared latent taste space. Items also have a category
and a price tier, which are correlated with their latent vector. That makes side
features informative, so a feature-aware model can recommend items it has never
seen interacted with (cold start). Item popularity follows a power law, the main
trap for recommenders: optimizing accuracy alone tends to just recommend bestsellers.

Interactions are sampled sequentially with timestamps, so the split can be
temporal (leave-last-out), the protocol that matches production.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    interactions: pd.DataFrame  # user, item, ts
    item_features: pd.DataFrame  # item, category, price_tier
    user_features: pd.DataFrame  # user, age_bucket, region
    n_users: int
    n_items: int


def make_dataset(n_users=6000, n_items=3000, n_categories=20, dim=16, seed=0) -> Dataset:
    rng = np.random.default_rng(seed)
    cat_centers = rng.normal(0, 1, (n_categories, dim))
    item_cat = rng.integers(0, n_categories, n_items)
    item_vec = cat_centers[item_cat] * 0.8 + rng.normal(0, 0.6, (n_items, dim))
    price = np.clip(np.round((item_vec[:, 0] + rng.normal(0, 0.7, n_items)) + 1.5), 0, 3).astype(int)
    popularity = rng.pareto(1.2, n_items) + 1
    log_pop = np.log(popularity) * 0.9

    age = rng.integers(0, 5, n_users)
    region = rng.integers(0, 4, n_users)
    age_dir = rng.normal(0, 0.5, (5, dim))
    user_vec = age_dir[age] + rng.normal(0, 0.9, (n_users, dim))

    rows = []
    for u in range(n_users):
        k = int(np.clip(rng.lognormal(3.0, 0.5), 8, 150))
        logits = item_vec @ user_vec[u] / np.sqrt(dim) * 2.2 + log_pop
        p = np.exp(logits - logits.max())
        p /= p.sum()
        items = rng.choice(n_items, size=k, replace=False, p=p)
        ts = np.sort(rng.uniform(0, 365, k))
        rows.append(pd.DataFrame({"user": u, "item": items, "ts": ts}))
    inter = pd.concat(rows, ignore_index=True)
    return Dataset(
        inter,
        pd.DataFrame({"item": np.arange(n_items), "category": item_cat, "price_tier": price}),
        pd.DataFrame({"user": np.arange(n_users), "age_bucket": age, "region": region}),
        n_users,
        n_items,
    )


@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame  # one (user, item) per user
    test: pd.DataFrame
    cold_items: np.ndarray  # items with no training interactions at all


def leave_last_out(ds: Dataset, cold_frac: float = 0.05, seed: int = 0) -> Split:
    """Per user: last interaction -> test, second-to-last -> valid, rest -> train.

    A random `cold_frac` of items is removed from train and valid entirely, simulating
    newly launched products; they appear only as test targets.
    """
    rng = np.random.default_rng(seed)
    cold = np.sort(rng.choice(ds.n_items, int(cold_frac * ds.n_items), replace=False))
    df = ds.interactions.sort_values(["user", "ts"])
    df["rank_from_end"] = df.groupby("user").cumcount(ascending=False)
    test = df[df["rank_from_end"] == 0]
    rest = df[df["rank_from_end"] > 0]
    rest = rest[~rest["item"].isin(cold)]
    rest = rest.assign(rank_from_end=rest.groupby("user").cumcount(ascending=False))
    valid = rest[rest["rank_from_end"] == 0]
    train = rest[rest["rank_from_end"] > 0]
    keep = lambda d: d[["user", "item", "ts"]].reset_index(drop=True)  # noqa: E731
    return Split(keep(train), keep(valid), keep(test), cold)
