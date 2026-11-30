"""Recommenders, from the simplest to an industry-style two-tower retrieval model.

Every model exposes `scores(users) -> [len(users), n_items]` so evaluation is uniform.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


def interaction_matrix(train, n_users, n_items) -> sp.csr_matrix:
    return sp.csr_matrix((np.ones(len(train), np.float32), (train["user"], train["item"])), shape=(n_users, n_items))


class Popularity:
    name = "popularity"

    def fit(self, R: sp.csr_matrix, **_):
        self.pop = np.asarray(R.sum(0)).ravel().astype(np.float32)
        return self

    def scores(self, users):
        return np.tile(self.pop, (len(users), 1))


class ItemKNN:
    """Item-item cosine similarity on co-occurrence, keeping the top-k neighbours per item."""

    name = "item_knn"

    def __init__(self, k: int = 300, shrink: float = 10.0):
        self.k, self.shrink = k, shrink

    def fit(self, R: sp.csr_matrix, **_):
        self.R = R
        co = (R.T @ R).toarray().astype(np.float32)
        norms = np.sqrt(np.diag(co))
        S = co / (np.outer(norms, norms) + self.shrink)
        np.fill_diagonal(S, 0)
        if self.k < S.shape[0]:
            thresh = -np.partition(-S, self.k, axis=1)[:, self.k : self.k + 1]
            S[S < thresh] = 0
        self.S = S
        return self

    def scores(self, users):
        return np.asarray(self.R[users] @ self.S)


class ImplicitALS:
    """Weighted matrix factorization for implicit feedback (Hu, Koren & Volinsky 2008).

    Confidence c = 1 + alpha for observed pairs, 1 for unobserved. Each alternating step
    solves a ridge regression per user/item in closed form using the Gramian trick:
    Y^T C_u Y = Y^T Y + Y^T (C_u - I) Y, where the second term only involves observed items.
    """

    name = "ials"

    def __init__(self, factors=64, reg=0.2, alpha=5.0, iters=12, seed=0):
        self.f, self.reg, self.alpha, self.iters, self.seed = factors, reg, alpha, iters, seed

    def _solve(self, M: sp.csr_matrix, Y: np.ndarray) -> np.ndarray:
        YtY = Y.T @ Y
        reg = self.reg * np.eye(self.f) * max(1, M.nnz / M.shape[0])
        X = np.zeros((M.shape[0], self.f), np.float32)
        for u in range(M.shape[0]):
            idx = M.indices[M.indptr[u] : M.indptr[u + 1]]
            if len(idx) == 0:
                continue
            Yu = Y[idx]
            A = YtY + self.alpha * Yu.T @ Yu + reg
            b = (1 + self.alpha) * Yu.sum(0)
            X[u] = np.linalg.solve(A, b)
        return X

    def fit(self, R: sp.csr_matrix, **_):
        rng = np.random.default_rng(self.seed)
        self.U = rng.normal(0, 0.01, (R.shape[0], self.f)).astype(np.float32)
        self.V = rng.normal(0, 0.01, (R.shape[1], self.f)).astype(np.float32)
        Rt = R.T.tocsr()
        for _ in range(self.iters):
            self.U = self._solve(R, self.V)
            self.V = self._solve(Rt, self.U)
        return self

    def scores(self, users):
        return self.U[users] @ self.V.T


class Tower(nn.Module):
    def __init__(self, n_ids, feature_cards, dim, use_id=True):
        super().__init__()
        self.use_id = use_id
        self.id_emb = nn.Embedding(n_ids, dim) if use_id else None
        self.feat_emb = nn.ModuleList(nn.Embedding(c, dim) for c in feature_cards)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        for e in self.feat_emb:
            nn.init.normal_(e.weight, std=0.05)
        if use_id:
            nn.init.normal_(self.id_emb.weight, std=0.05)

    def forward(self, ids, feats, id_mask=None):
        z = sum(e(feats[:, j]) for j, e in enumerate(self.feat_emb))
        if self.use_id:
            idz = self.id_emb(ids)
            if id_mask is not None:  # zero the ID embedding for cold items
                idz = idz * id_mask.unsqueeze(-1)
            z = z + idz
        z = z + self.mlp(z)
        return nn.functional.normalize(z, dim=-1)


class TwoTower:
    """Two-tower retrieval: user and item towers trained with in-batch sampled softmax.

    - logQ correction: in-batch negatives are sampled in proportion to popularity, so
      log(popularity) is subtracted from the logits; without it the model under-ranks
      popular items it has seen too often as negatives (Yi et al., RecSys 2019).
    - User tower = user ID + demographic features + mean of the user's history item
      embeddings (so new interactions update the user vector without retraining).
    - Item tower = item ID + category + price tier. ID dropout during training forces the
      feature path to carry signal, which is what makes cold-start items rankable.
    """

    name = "two_tower"

    def __init__(self, dim=64, epochs=25, batch=2048, lr=2e-3, temperature=0.2, id_dropout=0.2,
                 logq=True, device=None, seed=0):
        self.dim, self.epochs, self.batch, self.lr, self.t = dim, epochs, batch, lr, temperature
        self.id_dropout, self.logq, self.seed = id_dropout, logq, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, R: sp.csr_matrix, item_feats: np.ndarray, user_feats: np.ndarray, cold_items=None, verbose=False, **_):
        torch.manual_seed(self.seed)
        dev = torch.device(self.device)
        n_users, n_items = R.shape
        self.R = R
        self.cold = np.zeros(n_items, bool)
        if cold_items is not None:
            self.cold[cold_items] = True
        self.item_f = torch.as_tensor(np.array(item_feats), device=dev)
        self.user_f = torch.as_tensor(np.array(user_feats), device=dev)
        self.item_tower = Tower(n_items, item_feats.max(0) + 1, self.dim).to(dev)
        self.user_tower = Tower(n_users, user_feats.max(0) + 1, self.dim).to(dev)
        self.hist_proj = nn.Linear(self.dim, self.dim).to(dev)
        params = [*self.item_tower.parameters(), *self.user_tower.parameters(), *self.hist_proj.parameters()]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-5)

        coo = R.tocoo()
        users = torch.as_tensor(coo.row, device=dev, dtype=torch.long)
        items = torch.as_tensor(coo.col, device=dev, dtype=torch.long)
        pop = np.asarray(R.sum(0)).ravel() + 1
        logq = torch.as_tensor(np.log(pop / pop.sum()), device=dev, dtype=torch.float32)
        self.hist = self._history_matrix(R, dev)
        n = len(users)
        self.loss_history = []
        for ep in range(self.epochs):
            perm = torch.randperm(n, device=dev)
            total = 0.0
            for s in range(0, n, self.batch):
                b = perm[s : s + self.batch]
                u, i = users[b], items[b]
                mask = (torch.rand(len(i), device=dev) > self.id_dropout).float()
                iv = self.item_tower(i, self.item_f[i], mask)
                uv = self._user_vec(u)
                logits = uv @ iv.T / self.t
                if self.logq:
                    logits = logits - logq[i].unsqueeze(0)
                # Same item appearing twice in a batch is not a negative for itself.
                same = i.unsqueeze(0) == i.unsqueeze(1)
                logits = logits.masked_fill(same & ~torch.eye(len(i), dtype=torch.bool, device=dev), -1e9)
                loss = nn.functional.cross_entropy(logits, torch.arange(len(i), device=dev))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            self.loss_history.append(total / n)
            if verbose:
                print(f"    [two_tower] epoch {ep + 1} loss {total / n:.4f}")
        self._cache_items()
        return self

    @staticmethod
    def _history_matrix(R, dev):
        Rn = sp.diags(1 / np.maximum(np.asarray(R.sum(1)).ravel(), 1)) @ R
        coo = Rn.tocoo()
        idx = torch.as_tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
        return torch.sparse_coo_tensor(idx, torch.as_tensor(coo.data, dtype=torch.float32), R.shape, check_invariants=True).coalesce().to(dev)

    def _item_matrix(self):
        dev = self.item_f.device
        ids = torch.arange(self.R.shape[1], device=dev)
        mask = torch.as_tensor(~self.cold, device=dev, dtype=torch.float32)
        return self.item_tower(ids, self.item_f, mask)

    def _user_vec(self, u):
        # Mean of history item embeddings (ID part only, cheap) + user ID/feature tower.
        h = torch.index_select(self.hist, 0, u).to_dense() @ self.item_tower.id_emb.weight
        z = self.user_tower(u, self.user_f[u]) + self.hist_proj(h)
        return nn.functional.normalize(z, dim=-1)

    @torch.no_grad()
    def _cache_items(self):
        self.item_tower.eval()
        self.user_tower.eval()
        self.V = self._item_matrix()

    @torch.no_grad()
    def scores(self, users):
        u = torch.as_tensor(np.array(users), device=self.V.device, dtype=torch.long)
        return (self._user_vec(u) @ self.V.T).cpu().numpy()
