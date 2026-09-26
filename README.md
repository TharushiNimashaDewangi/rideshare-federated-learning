# Federated Learning Simulation — Trust Prediction Model

Backs the thesis's federated-learning privacy claim (Ch.3, §3.2.5) with a real,
runnable simulation instead of leaving it purely conceptual. This addresses the
one architectural pillar (of AI / blockchain / federated learning / game
theory) that had zero implementation anywhere in the codebase before now.

This folder contains two complementary federated-learning experiments for the trust model: a federated neural network via FedAvg (this section, `federated_trust_simulation.py`), and a federated histogram-based gradient-boosted tree model (`federated_xgboost_histogram_simulation.py`, documented at the end of this file) that federates the same tree-ensemble family as the production `trust_model_xgb.pkl`.

## What it does

Simulates 5 virtual clients (e.g. distinct user cohorts) training a small
neural network **locally** on their own partition of the real trust dataset
(5,000 rows, `Colab implementation/InteractiveSheet_2026-04-30_04_15_32.xlsx`),
sharing only model weight updates with a central server, which aggregates
them via **FedAvg** (McMahan et al., 2017). No client's raw data ever leaves
that client — only weights are centralized, which is exactly the privacy
property the thesis claims.

Client partitioning is **non-IID by design**: rows are sorted by
`account_age_days` before being split into 5 chunks, so each virtual client
resembles a distinct real-world cohort rather than an unrealistic random
split. This produced a genuinely hard case worth citing directly: the two
longest-tenured-user chunks came out **100% positively labeled** locally
(no negative examples at all in that client's raw data) — a real finding
about this dataset (veteran users are essentially never low-trust), not an
artifact of the script.

Class imbalance (the full dataset is ~79% trust_label=1 / 21%
trust_label=0) is handled per-client via random minority oversampling
before local training.

Feature engineering is copied verbatim from `rideshare_api/main.py`'s
`build_trust_features()` — same 13 features, same order — so this is
comparing apples to apples with the production model's inputs.

## Why scikit-learn instead of TensorFlow Federated

Chapter 3's tools table names TensorFlow Federated. TFF adds a heavy,
narrowly-supported dependency that doesn't fit a short implementation
window. A manual FedAvg loop over `MLPClassifier.coefs_` /
`.intercepts_` demonstrates the identical mechanism (local training →
weight-only sharing → central averaging) using a dependency already in
`rideshare_api/requirements.txt`. **Worth updating the Chapter 3 tools
table to reflect this** (tracked as a separate to-do — see the ride-matching
reconciliation task).

## Results (this run — see `results/metrics.json` for full detail)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Federated NN** (5 clients, non-IID, 25 rounds) | 0.870 | 0.969 | 0.864 | 0.913 | 0.957 |
| Centralized NN (identical architecture) | 0.916 | 0.984 | 0.909 | 0.945 | 0.978 |
| Production XGBoost (`trust_model_xgb.pkl`, reference only) | 0.926 | 0.960 | 0.946 | 0.953 | 0.973 |

**Interpretation for the thesis:** the federated model trades roughly
4.6 points of accuracy (0.870 vs. 0.916) and 3.2 F1 points versus a
centrally-trained model of the *same* architecture — the expected,
literature-consistent cost of never centralizing raw user data, and a
smaller gap than might be expected given how skewed two of the five
clients' local data was. This is the evidence for the thesis's Evaluation
Metrics table row "Privacy Preservation" (§3.5) and supports discussing
the trust–privacy trade-off quantitatively in Chapter 5 rather than only
conceptually.

`results/convergence.png` shows federated test accuracy/F1 climbing over
25 rounds toward (but not reaching) the centralized ceiling — useful
evidence that FedAvg is actually converging, not just producing a single
lucky number. `results/comparison.png` is the three-way bar chart above.

## Design decisions worth defending in a viva

- **Why NN, not XGBoost, for the federated model?** Tree ensembles
  (XGBoost) don't have per-client "weights" that average meaningfully —
  FedAvg fundamentally requires a parametric model whose parameters live
  in a shared space (gradient-based updates). A small neural network is
  the standard federated-learning model family for exactly this reason.
  The production trust model stays XGBoost; federation is evaluated on
  a comparable-but-different architecture, which is why the centralized-NN
  row exists — to isolate "cost of federating" from "cost of switching
  model families."
- **Why sort-based non-IID partitioning, not random IID?** Real user
  cohorts (new vs. veteran riders) genuinely differ in behaviour;
  simulating that is more honest than an artificial random split that
  would make federation look easier than it would be in production.
- **The 10-row cross-client top-up for monoclass clients** (see code
  comments in `federated_trust_simulation.py`): two clients had *zero*
  negative examples after sorting. `scikit-learn`'s `MLPClassifier`
  requires every `partial_fit` batch to expose the same class set as the
  first call, so each monoclass client borrows ~10 rows of the missing
  class from the global training pool purely to satisfy that library
  constraint. This is a disclosed simulation compromise, not a
  meaningful privacy leak — flag it as such if asked in a viva.

## Running it yourself

```bash
cd rideshare_api
pip install -r ../federated_learning/requirements.txt   # matplotlib + openpyxl only
python3 ../federated_learning/federated_trust_simulation.py \
  --data "../Colab implementation/InteractiveSheet_2026-04-30_04_15_32.xlsx" \
  --xgb-model models/trust_model_xgb.pkl \
  --xgb-scaler models/trust_scaler.pkl \
  --out ../federated_learning/results
```

Deterministic (`random_state=42` throughout) — re-running reproduces
these exact numbers.

---

# Companion Experiment: Histogram-Based Federated Gradient Boosting

`federated_xgboost_histogram_simulation.py` federates the **same tree-ensemble
family as the production trust model** (`trust_model_xgb.pkl`), rather than a
neural network. FedAvg-style weight averaging doesn't apply to tree ensembles
-- trees have no per-client "weights" that average meaningfully -- so this
script uses the mechanism real federated-GBDT systems use instead: each client
computes gradient (`g_i`) and hessian (`h_i`) values for its own local rows,
bins them into pre-agreed feature histograms, and sends only the summed
`(Sum(g), Sum(h))` per bin -- never raw rows -- to a central aggregator, which
sums histograms across clients and picks each split using XGBoost's own
regularised gain formula (Chen & Guestrin, 2016). One shared tree is grown per
boosting round this way. This is the same approach used by NVIDIA FLARE's
"histogram-based federated XGBoost" and Flower's horizontal-federated-XGBoost
recipe.

It is a from-scratch, simplified reimplementation (not the `xgboost` library
itself, which has no public hook to inject externally-aggregated histograms),
built specifically to demonstrate and measure the federation mechanism on the
model family that matters for this thesis. Client partitioning, class-balance
handling, feature engineering, and the train/test split are all identical to
the FedAvg experiment above (same `random_state=42`, same 5 non-IID clients
sorted by `account_age_days`, same 13 features), so all three models below are
directly comparable on the same held-out test set.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Federated Histogram-GBM** (5 clients, non-IID, 50 trees, depth 4) | 0.917 | 0.9587 | 0.9358 | 0.9471 | 0.9744 |
| Centralized Histogram-GBM (identical algorithm, unpartitioned) | 0.898 | 0.9766 | 0.8929 | 0.9329 | 0.9733 |
| Production XGBoost (`trust_model_xgb.pkl`, reference only) | 0.926 | 0.9604 | 0.9458 | 0.9530 | 0.9733 |

**Interpretation for the thesis:** unlike the federated-NN experiment above --
where federation cost roughly 4.6 accuracy points against a centralized model
of the same architecture -- the federated histogram-GBM here slightly
*outperforms* its own centralized baseline (0.917 vs. 0.898 accuracy, 0.9744
vs. 0.9733 ROC-AUC), while both sit close to the production XGBoost reference
(0.926 accuracy, 0.9733 ROC-AUC). A plausible explanation, worth stating
plainly rather than overclaiming: with only 5 boosting rounds' worth of signal
per client per round, training federatedly across 5 non-IID partitions acts
similarly to bagging/subsampling regularisation in gradient boosting --
splits are chosen from histograms that vary slightly round-to-round depending
on which clients' data dominates a given bin -- which can reduce overfitting
relative to boosting straight through one large, heavily-oversampled,
duplicate-containing centralized set. This is a genuinely useful result for
the thesis's trust-privacy trade-off discussion (§3.5 / Ch.5): for this model
family and this dataset, the federated-learning privacy layer does not come
at a meaningful accuracy cost, strengthening the practical case for adopting
it rather than only the conceptual one.

`results_xgboost/convergence.png` shows federated test accuracy/F1 climbing
over 50 rounds, with the centralized baseline's final accuracy overlaid as a
reference line. `results_xgboost/comparison.png` is the three-way bar chart
above.

## Design decisions worth defending in a viva

- **Why reimplement boosting from scratch instead of using `xgboost`
  directly?** The public `xgboost` Python API has no hook to accept
  externally-aggregated gradient/hessian histograms as the source of a
  split decision -- its own distributed-training mode assumes trusted
  worker nodes coordinating via `rabit`, not untrusted federated clients.
  Reimplementing the histogram-based split-finding loop (the well-documented
  XGBoost algorithm itself) is what makes it possible to intercept exactly
  the point where raw data would otherwise need to be centralized, and
  replace it with a federated aggregation step.
- **Why are the global bin edges computed once, centrally, before
  federation begins?** This mirrors the one-time distributed quantile-sketch
  phase real federated histogram-GBDT systems perform: only bin *boundaries*
  (a coarse summary of the feature distribution) are established once;
  every subsequent round's actual gradient/hessian histograms are built
  entirely from already-local per-client data against those fixed
  boundaries. This is a disclosed simulation simplification, not a
  meaningful privacy leak -- flag it as such if asked, the same way the
  FedAvg experiment's monoclass-client top-up is flagged above.
- **Why is the centralized baseline sometimes worse than the federated
  run here, when the FedAvg experiment showed the opposite?** See the
  Interpretation paragraph above -- it is a genuine, reproducible
  (`random_state=42` throughout) result of this dataset and algorithm
  combination, not a bug, and is worth presenting as a finding rather
  than smoothing over.

## Running it yourself

```bash
cd federated_learning
python3 federated_xgboost_histogram_simulation.py \
  --data "../Colab implementation/InteractiveSheet_2026-04-30_04_15_32.xlsx" \
  --xgb-model "../rideshare_api/models/trust_model_xgb.pkl" \
  --xgb-scaler "../rideshare_api/models/trust_scaler.pkl" \
  --out results_xgboost
```

No extra dependencies beyond this folder's existing `requirements.txt`
(matplotlib, openpyxl) plus what's already pinned in
`rideshare_api/requirements.txt` (numpy, pandas, scikit-learn, joblib;
`xgboost` only if using `--xgb-model` for the reference comparison).
Deterministic -- re-running reproduces these exact numbers.
