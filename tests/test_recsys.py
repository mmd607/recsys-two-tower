import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from recsys.cli import main
from recsys.data import leave_last_out, make_dataset
from recsys.evaluate import evaluate_model, metrics, rank_of_target
from recsys.models import ImplicitALS, ItemKNN, Popularity, TwoTower, interaction_matrix


@pytest.fixture(scope="module")
def small():
    ds = make_dataset(n_users=800, n_items=400, seed=1)
    split = leave_last_out(ds, seed=1)
    R = interaction_matrix(split.train, ds.n_users, ds.n_items)
    return ds, split, R


def test_split_is_temporal_and_cold_items_absent(small):
    ds, split, _ = small
    last_train = split.train.groupby("user")["ts"].max()
    assert (split.test.set_index("user")["ts"] >= last_train.reindex(split.test["user"]).fillna(-1).to_numpy()).all()
    assert split.test["user"].is_unique and split.valid["user"].is_unique
    assert not split.train["item"].isin(split.cold_items).any()
    assert not split.valid["item"].isin(split.cold_items).any()


def test_rank_excludes_seen_items():
    class Fixed:
        def scores(self, users):
            return np.tile(np.array([5.0, 4.0, 3.0, 2.0]), (len(users), 1))

    seen = sp.csr_matrix(np.array([[1, 0, 0, 0]]))
    ranks, top = rank_of_target(Fixed(), np.array([0]), np.array([2]), seen)
    assert ranks[0] == 1  # item 0 is masked, item 1 ranks above the target
    assert top[0, 0] == 1


def test_metric_values():
    ranks = np.array([0, 4, 30])
    top = np.tile(np.arange(20), (3, 1))
    m = metrics(ranks, top, np.ones(20), np.arange(20) % 2, k=10)
    assert m["Recall@10"] == pytest.approx(2 / 3)
    assert m["NDCG@10"] == pytest.approx((1 + 1 / np.log2(6)) / 3)
    assert m["Coverage@10"] == pytest.approx(10 / 20)


def test_popularity_and_knn_shapes(small):
    ds, split, R = small
    for model in (Popularity().fit(R), ItemKNN(k=20).fit(R)):
        s = model.scores(np.array([0, 1, 2]))
        assert s.shape == (3, ds.n_items)


def test_ials_reconstructs_observed_better_than_unobserved(small):
    ds, split, R = small
    m = ImplicitALS(factors=16, iters=5).fit(R)
    S = m.scores(np.arange(100))
    obs = R[:100].toarray().astype(bool)
    assert S[obs].mean() > S[~obs].mean() + 0.1


def test_models_beat_popularity(small):
    ds, split, R = small
    pop = evaluate_model(Popularity().fit(R), split, ds.n_users, ds.n_items, ds.item_features)
    knn = evaluate_model(ItemKNN(k=100).fit(R), split, ds.n_users, ds.n_items, ds.item_features)
    assert knn["Recall@20"] > pop["Recall@20"]


def test_two_tower_trains_and_handles_cold_items(small):
    ds, split, R = small
    itf = ds.item_features[["category", "price_tier"]].to_numpy()
    uf = ds.user_features[["age_bucket", "region"]].to_numpy()
    tt = TwoTower(dim=32, epochs=6, batch=1024, device="cpu").fit(R, itf, uf, cold_items=split.cold_items)
    assert tt.loss_history[-1] < tt.loss_history[0]
    r = evaluate_model(tt, split, ds.n_users, ds.n_items, ds.item_features)
    pop = evaluate_model(Popularity().fit(R), split, ds.n_users, ds.n_items, ds.item_features)
    assert r["Recall@20"] > pop["Recall@20"]
    s = tt.scores(np.array([0]))
    assert np.isfinite(s[0, split.cold_items]).all()  # cold items are scorable


def test_cli_smoke(tmp_path):
    assert main(["benchmark", "--users", "500", "--items", "300", "--epochs", "2", "--device", "cpu",
                 "--out", str(tmp_path), "--no-plot"]) == 0
    t = pd.read_csv(tmp_path / "results.csv", index_col=0)
    assert {"two_tower", "item_knn", "ials"} <= set(t.index)
