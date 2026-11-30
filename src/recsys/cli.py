"""Benchmark recommenders on a temporal leave-last-out split with full-catalog ranking."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .data import leave_last_out, make_dataset
from .evaluate import evaluate_model
from .models import ImplicitALS, ItemKNN, Popularity, TwoTower, interaction_matrix


def run(n_users=6000, n_items=3000, epochs=25, device=None, seed=0, verbose=True):
    ds = make_dataset(n_users, n_items, seed=seed)
    split = leave_last_out(ds, seed=seed)
    R = interaction_matrix(split.train, ds.n_users, ds.n_items)
    item_f = ds.item_features[["category", "price_tier"]].to_numpy()
    user_f = ds.user_features[["age_bucket", "region"]].to_numpy()
    if verbose:
        print(f"{ds.n_users} users, {ds.n_items} items, {len(split.train):,} train interactions, "
              f"density {R.nnz / (ds.n_users * ds.n_items):.4f}, {len(split.cold_items)} cold-start items")

    candidates = {
        "popularity": Popularity(),
        "item_knn": ItemKNN(),
        "ials": ImplicitALS(),
        "two_tower": TwoTower(epochs=epochs, device=device, seed=seed),
        "two_tower_no_logq": TwoTower(epochs=epochs, device=device, seed=seed, logq=False),
        "two_tower_no_id_dropout": TwoTower(epochs=epochs, device=device, seed=seed, id_dropout=0.0),
    }
    rows, fitted = {}, {}
    for name, m in candidates.items():
        t0 = time.time()
        m.fit(R, item_feats=item_f, user_feats=user_f, cold_items=split.cold_items)
        secs = time.time() - t0
        rows[name] = {**evaluate_model(m, split, ds.n_users, ds.n_items, ds.item_features), "fit_seconds": round(secs, 1)}
        fitted[name] = m
        if verbose:
            r = rows[name]
            print(f"  {name:24s} Recall@10 {r['Recall@10']:.4f}  NDCG@10 {r['NDCG@10']:.4f}  "
                  f"Coverage@10 {r['Coverage@10']:.3f}  ColdRecall@20 {r['ColdRecall@20']:.3f}  ({secs:.1f}s)")
    return pd.DataFrame(rows).T, fitted, (ds, split)


def plot(table: pd.DataFrame, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"popularity": "#9ca3af", "item_knn": "#f59e0b", "ials": "#16a34a", "two_tower": "#2563eb",
              "two_tower_no_logq": "#93c5fd", "two_tower_no_id_dropout": "#7c3aed"}
    for name, r in table.iterrows():
        ax[0].scatter(r["Coverage@10"], r["Recall@20"], s=90, color=colors.get(name, "#333"), zorder=3)
        ax[0].annotate(name, (r["Coverage@10"], r["Recall@20"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax[0].set(xlabel="Catalog coverage@10", ylabel="Recall@20", title="Accuracy vs catalog coverage")
    ax[0].grid(alpha=0.3)
    names = list(table.index)
    ax[1].barh(names, table["ColdRecall@20"], color=[colors.get(n, "#333") for n in names])
    ax[1].set(xlabel="Recall@20 on cold-start items (no training interactions)", title="Cold-start capability")
    ax[1].invert_yaxis()
    fig.tight_layout()
    path = out / "benchmark.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="recsys", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--users", type=int, default=6000)
    b.add_argument("--items", type=int, default=3000)
    b.add_argument("--epochs", type=int, default=25)
    b.add_argument("--device", default=None)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", type=Path, default=Path("outputs"))
    b.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    table, fitted, _ = run(a.users, a.items, a.epochs, a.device, a.seed)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\nTest (last interaction per user, ranked against the full catalog):")
        print(table.round(4).to_string())
    a.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out / "results.csv")
    if not a.no_plot:
        print(f"Plot: {plot(table, a.out)}")
    tt = fitted.get("two_tower")
    (a.out / "summary.json").write_text(json.dumps(
        {"results": table.round(5).to_dict(orient="index"),
         "two_tower_loss": getattr(tt, "loss_history", [])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
