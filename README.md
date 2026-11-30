# Recommender Systems: from Popularity to a Two-Tower Retrieval Model

This project benchmarks four generations of implicit-feedback recommenders under the same **production-style protocol**:

- **Temporal leave-last-out split.** Each user's last interaction is the test item and the one before it is used for validation.
- **Ranking against the full catalog.** There is no sampled-negatives shortcut, which is known to inflate scores.
- **Metrics beyond accuracy.** Coverage, novelty and diversity are reported alongside accuracy.
- **A cold-start test.** 5% of items are hidden from training entirely, as if they were newly launched products.

| Model | Idea |
|---|---|
| Popularity | recommend the bestsellers |
| ItemKNN | item-item cosine on co-occurrence, top-300 neighbours, shrinkage |
| **iALS** | weighted matrix factorization for implicit feedback (Hu, Koren & Volinsky 2008), closed-form alternating least squares with the Gramian trick, written in numpy |
| **Two-tower** | PyTorch retrieval model trained with in-batch sampled softmax: **logQ popularity correction**, **ID dropout** for cold start, a user tower built from demographics plus the user's history |

![Benchmark](docs/benchmark.png)

## Results (6,000 users, 3,000 items, 115k training interactions, density 0.64%)

Hyperparameters were tuned on the **validation** item, and the table reports the **test** item.

| Model | Recall@10 | NDCG@10 | Recall@20 | Coverage@10 | Novelty@10 | Cold-start Recall@20 |
|---|---|---|---|---|---|---|
| Popularity | 0.064 | 0.035 | 0.104 | 0.7% | 7.20 | 0 |
| ItemKNN | 0.137 | 0.075 | 0.193 | 15.2% | 8.02 | 0 |
| iALS | 0.112 | 0.061 | 0.163 | 24.6% | 9.24 | 0 |
| **Two-tower** | 0.135 | 0.073 | **0.201** | **43.3%** | 9.58 | **0.129** |
| ablation: no logQ correction | 0.044 | 0.022 | 0.081 | 99.6% | 13.11 | 0.222 |
| ablation: no ID dropout | **0.141** | **0.077** | **0.207** | 39.7% | 9.12 | 0.004 |

## What the numbers show

- **The two-tower model matches ItemKNN on accuracy and leads on Recall@20.** It does so while covering **2.8× more of the catalog** (43% vs 15% of items appear in someone's top 10). ItemKNN mostly recycles popular neighbours.
- **Cold start is where the architecture pays off.** Items with zero interactions get no recommendations at all from ItemKNN, iALS or popularity. The two-tower item tower scores them from category and price tier, so **12.9% of cold-start test items reach the user's top 20**.
- **ID dropout is the cold-start switch.** Without it, warm accuracy rises slightly (Recall@10 0.141), but cold-start recall falls to 0.4%: the model leans on ID embeddings and never learns to use features alone. The default keeps 20% dropout. Which setting is right depends on how fast the catalog changes, and this table puts a number on that tradeoff.
- **The logQ correction is essential.** In-batch negatives are sampled in proportion to popularity, so without the correction popular items are over-penalized. The model then recommends obscure items (99.6% coverage) and accuracy collapses to 0.044.
- **The temperature of the softmax mattered more than model size** in tuning. On validation, Recall@10 moved from 0.086 at τ=0.05 to 0.147 at τ=0.2, while doubling the embedding size changed almost nothing.

## The two-tower model

```
user tower:  ID emb + age-bucket emb + region emb + Linear(mean of history item-ID embs) -> MLP residual -> L2 norm
item tower:  ID emb (x dropout mask) + category emb + price-tier emb -> MLP residual -> L2 norm
loss:        softmax over the batch of (user, item) pairs; logits = <u, v> / tau - log q(item)
             duplicate items inside a batch are masked so an item is never its own negative
serving:     item embeddings precomputed once; scoring = one matrix product (ANN-index ready)
```

## Quick start

```bash
pip install -e ".[dev]"
recsys benchmark --out outputs        # ~2 min with CUDA
pytest                                # 8 tests
```

The tests cover temporal ordering of the split, cold items missing from training, masking of seen items, metric math, iALS fitting observed entries, models beating popularity, the two-tower loss going down and cold items being scorable, and a CLI smoke test.

## Layout

```
src/recsys/
  data.py       synthetic users/items with latent tastes, power-law popularity, side features; temporal split + cold items
  models.py     Popularity, ItemKNN, ImplicitALS, TwoTower
  evaluate.py   full-catalog ranking, Recall/NDCG/MRR, coverage, novelty, diversity, cold-start recall
  cli.py        `recsys benchmark`, plot
```

## License

MIT
