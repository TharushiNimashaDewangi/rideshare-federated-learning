"""
Simulated Federated Learning for the Trust Prediction Model
Histogram-Based Gradient Boosting (federating the XGBoost model family)
=========================================================================

Research/evaluation artifact for:
  "A Trust-Aware Hybrid Architecture for Non-Commercial Peer-to-Peer Ride-Sharing"

Purpose
-------
Complements federated_trust_simulation.py, which federates a small neural
network via FedAvg weight-averaging. That script deliberately did NOT
federate the production trust model's own algorithm family (gradient-
boosted trees), because tree ensembles have no per-client "weights" that
can be averaged the way neural-network weights are averaged.

This script federates the tree family instead, using the mechanism real
federated-GBDT systems use: histogram-based gradient/hessian aggregation
(the same approach as NVIDIA FLARE's "histogram-based federated XGBoost"
and Flower's horizontal-federated-XGBoost recipe). What IS additive
across clients in gradient boosting is each sample's per-round gradient
(g_i) and hessian (h_i) contribution to the loss. Each client bins its
own local rows into shared, pre-agreed feature histograms and sends only
the summed (Sum(g), Sum(h)) per bin -- never raw rows -- to a central
aggregator, which sums those histograms across clients and picks the
split that maximises XGBoost's own regularised gain formula (Chen &
Guestrin, 2016, "XGBoost: A Scalable Tree Boosting System"). One shared
tree is grown per boosting round this way; the resulting ensemble is
architecturally the same family as trust_model_xgb.pkl, just trained
federatedly.

What this is NOT
-----------------
Not a production replacement for trust_model_xgb.pkl, which remains the
deployed model per project convention. This is a from-scratch, simplified
reimplementation of histogram-based gradient boosting (not the `xgboost`
library itself, which has no public hook to inject externally-aggregated
histograms) -- built to demonstrate and measure the federation mechanism
itself, matching the thesis's stated federated-learning simulation scope
(Ch.1, 1.6 / Ch.3, 3.7).

Design choices (and why)
-------------------------
- Global quantile bin edges are computed ONCE, before federated training
  begins, from the full training feature distribution. This mirrors the
  one-time distributed quantile-sketch phase real federated histogram-GBDT
  systems perform: only bin BOUNDARIES (a coarse summary) are established
  centrally once; every subsequent round's histograms are built entirely
  from already-local per-client data against those fixed boundaries, and
  no raw row ever leaves a client. This is a disclosed simulation
  simplification, in the same spirit as federated_trust_simulation.py's
  disclosed monoclass-client top-up.
- Non-IID client partitioning, class-imbalance handling, feature
  engineering, and the train/test split are all IDENTICAL to
  federated_trust_simulation.py (same random_state=42, same 5 clients
  sorted by account_age_days, same 13 features from build_trust_features)
  so both federated experiments -- NN/FedAvg and XGBoost-family/histogram
  -- are directly comparable to each other and to the production model on
  the same held-out test set.
- A centralized baseline of the SAME custom histogram-boosting algorithm
  (trained on the unpartitioned data) is also trained, isolating "cost of
  federating" from "cost of the algorithm itself" -- the same structural
  motif federated_trust_simulation.py uses with its centralized-NN row.

Research: A Trust-Aware Hybrid Architecture for
          Non-Commercial Peer-to-Peer Ride-Sharing
Student:  K.T.N. Dewangi | 258216F | University of Moratuwa
=========================================================================

Usage
-----
    python3 federated_xgboost_histogram_simulation.py --data InteractiveSheet.xlsx --out results_xgboost

Outputs (written to --out)
---------------------------
    metrics.json     - full metrics for federated / centralized histogram-GBM / production XGBoost
    convergence.png   - test accuracy & F1 vs. federated round
    comparison.png     - bar chart across the three models
    federated_xgboost_histogram_simulation.log - run log
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
)
log = logging.getLogger("federated_xgboost_histogram_simulation")

RANDOM_STATE = 42
N_CLIENTS = 5
N_TREES = 50
MAX_DEPTH = 4
LEARNING_RATE = 0.1
N_BINS = 32
LAMBDA_REG = 1.0
GAMMA = 0.0
MIN_CHILD_SAMPLES = 5


# ════════════════════════════════════════════════════════════════
# Feature engineering & class-balance helper -- copied verbatim from
# federated_trust_simulation.py, which itself mirrors
# rideshare_api/main.py::build_trust_features(), so all three
# experiments (federated NN, federated histogram-GBM, production
# XGBoost) share identical inputs.
# ════════════════════════════════════════════════════════════════
def build_trust_features(df: pd.DataFrame) -> np.ndarray:
    avg_rating        = df["avg_rating"].to_numpy(dtype=float)
    completed_trips   = df["completed_trips"].to_numpy(dtype=float)
    cancellation_rate = df["cancellation_rate"].to_numpy(dtype=float)
    sentiment_score    = df["sentiment_score"].to_numpy(dtype=float)
    complaint_count    = df["complaint_count"].to_numpy(dtype=float)
    account_age_days  = df["account_age_days"].to_numpy(dtype=float)
    acceptance_rate    = df["acceptance_rate"].to_numpy(dtype=float)

    log_trips           = np.log1p(completed_trips)
    log_age              = np.log1p(account_age_days)
    log_complaints       = np.log1p(complaint_count)
    rating_x_acceptance  = avg_rating * acceptance_rate
    cancel_x_complaints  = cancellation_rate * complaint_count
    sentiment_x_rating    = sentiment_score * avg_rating

    return np.column_stack([
        avg_rating, completed_trips, cancellation_rate,
        sentiment_score, complaint_count, account_age_days, acceptance_rate,
        log_trips, log_age, log_complaints,
        rating_x_acceptance, cancel_x_complaints, sentiment_x_rating,
    ])


def random_oversample(X: np.ndarray, y: np.ndarray, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    """Balance a local client's data by duplicating minority-class rows
    (with replacement) up to the majority-class count."""
    rng = np.random.RandomState(random_state)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return X, y
    majority_count = counts.max()
    X_parts, y_parts = [X], [y]
    for cls, cnt in zip(classes, counts):
        if cnt == majority_count:
            continue
        deficit = majority_count - cnt
        idx = np.where(y == cls)[0]
        sampled = rng.choice(idx, size=deficit, replace=True)
        X_parts.append(X[sampled])
        y_parts.append(y[sampled])
    return np.vstack(X_parts), np.concatenate(y_parts)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def compute_bin_edges(X: np.ndarray, n_bins: int) -> list[np.ndarray]:
    """Global quantile bin edges per feature, computed ONCE before
    federated training begins -- see the module docstring's disclosed
    simplification. Only these boundaries are shared; every later round's
    gradient/hessian histograms are computed from already-local data."""
    n_features = X.shape[1]
    edges = []
    for f in range(n_features):
        qs = np.quantile(X[:, f], np.linspace(0, 1, n_bins + 1))
        qs = np.unique(qs)
        if len(qs) < 2:
            qs = np.array([qs[0] - 1e-6, qs[0] + 1e-6])
        edges.append(qs)
    return edges


def assign_bins(X: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    """Map each row's per-feature value to a bin index using the shared
    global edges. Performed locally, per client, on that client's own
    rows only."""
    n_rows, n_features = X.shape
    bins = np.zeros((n_rows, n_features), dtype=np.int32)
    for f in range(n_features):
        e = edges[f]
        idx = np.searchsorted(e, X[:, f], side="right") - 1
        bins[:, f] = np.clip(idx, 0, len(e) - 2)
    return bins


class TreeNode:
    __slots__ = ("feature", "threshold", "left", "right", "weight", "is_leaf")

    def __init__(self):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.weight = 0.0
        self.is_leaf = True


class FederatedHistogramBooster:
    """
    A from-scratch gradient boosting classifier (logistic loss, XGBoost's
    own gain / leaf-weight formulas) whose tree-growth splits come from
    gradient/hessian histograms that may be aggregated across multiple
    federated clients rather than computed centrally.

    fit_federated(client_X, client_y, ...) trains genuinely federated,
    aggregating histograms across len(client_X) clients each round.
    fit_centralized(X, y, ...) trains the identical algorithm as a
    single "client" covering the whole unpartitioned set -- the fair
    federation-cost baseline.
    """

    def __init__(self, n_bins_per_feature, n_trees=N_TREES, max_depth=MAX_DEPTH,
                 learning_rate=LEARNING_RATE, lambda_reg=LAMBDA_REG, gamma=GAMMA,
                 min_child_samples=MIN_CHILD_SAMPLES):
        self.n_bins_per_feature = n_bins_per_feature
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.lambda_reg = lambda_reg
        self.gamma = gamma
        self.min_child_samples = min_child_samples
        self.trees: list[dict] = []
        self.base_score = 0.0

    # ── one federated (or single-client) tree ──────────────────────
    def _build_tree(self, client_bins, client_g, client_h, edges):
        n_clients = len(client_bins)
        root_masks = [np.ones(len(g), dtype=bool) for g in client_g]
        nodes = {0: TreeNode()}
        frontier = [(0, root_masks, 0)]
        next_id = 1

        while frontier:
            node_id, masks, depth = frontier.pop(0)
            node = nodes[node_id]

            G_total = sum(client_g[c][masks[c]].sum() for c in range(n_clients))
            H_total = sum(client_h[c][masks[c]].sum() for c in range(n_clients))
            n_samples = sum(int(masks[c].sum()) for c in range(n_clients))

            if depth >= self.max_depth or n_samples < 2 * self.min_child_samples:
                node.is_leaf = True
                node.weight = -G_total / (H_total + self.lambda_reg)
                continue

            best_gain, best_feature, best_bin = -np.inf, None, None
            n_features = client_bins[0].shape[1]

            for f in range(n_features):
                n_bins_f = self.n_bins_per_feature[f]
                hist_g = np.zeros(n_bins_f)
                hist_h = np.zeros(n_bins_f)
                for c in range(n_clients):
                    m = masks[c]
                    if not m.any():
                        continue
                    b = client_bins[c][m, f]
                    hist_g += np.bincount(b, weights=client_g[c][m], minlength=n_bins_f)
                    hist_h += np.bincount(b, weights=client_h[c][m], minlength=n_bins_f)

                GL = np.cumsum(hist_g)[:-1]
                HL = np.cumsum(hist_h)[:-1]
                GR = G_total - GL
                HR = H_total - HL
                valid = (HL > 0) & (HR > 0)
                if not valid.any():
                    continue
                gain = 0.5 * (GL ** 2 / (HL + self.lambda_reg) +
                              GR ** 2 / (HR + self.lambda_reg) -
                              G_total ** 2 / (H_total + self.lambda_reg)) - self.gamma
                gain = np.where(valid, gain, -np.inf)
                bin_idx = int(np.argmax(gain))
                if gain[bin_idx] > best_gain:
                    best_gain, best_feature, best_bin = gain[bin_idx], f, bin_idx

            if best_feature is None or best_gain <= 0:
                node.is_leaf = True
                node.weight = -G_total / (H_total + self.lambda_reg)
                continue

            threshold = edges[best_feature][best_bin + 1]
            node.is_leaf = False
            node.feature = best_feature
            node.threshold = threshold

            left_masks, right_masks = [], []
            for c in range(n_clients):
                m = masks[c]
                go_left = m & (client_bins[c][:, best_feature] <= best_bin)
                left_masks.append(go_left)
                right_masks.append(m & ~go_left)

            left_id, right_id = next_id, next_id + 1
            next_id += 2
            nodes[left_id] = TreeNode()
            nodes[right_id] = TreeNode()
            node.left, node.right = left_id, right_id
            frontier.append((left_id, left_masks, depth + 1))
            frontier.append((right_id, right_masks, depth + 1))

        return nodes

    def _predict_tree_raw(self, nodes, X):
        n = X.shape[0]
        out = np.zeros(n)
        current = {0: np.arange(n)}
        while current:
            nxt = {}
            for nid, idx in current.items():
                node = nodes[nid]
                if node.is_leaf:
                    out[idx] = node.weight
                    continue
                go_left = X[idx, node.feature] <= node.threshold
                left_idx, right_idx = idx[go_left], idx[~go_left]
                if len(left_idx):
                    nxt[node.left] = np.concatenate([nxt.get(node.left, np.array([], dtype=int)), left_idx])
                if len(right_idx):
                    nxt[node.right] = np.concatenate([nxt.get(node.right, np.array([], dtype=int)), right_idx])
            current = nxt
        return out

    def _predict_all(self, X):
        raw = np.full(X.shape[0], self.base_score)
        for nodes in self.trees:
            raw += self.learning_rate * self._predict_tree_raw(nodes, X)
        return raw

    @staticmethod
    def _evaluate(raw_scores, y_true):
        proba = sigmoid(raw_scores)
        y_pred = (proba >= 0.5).astype(int)
        return {
            "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall":    round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1":        round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "roc_auc":   round(float(roc_auc_score(y_true, proba)), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }

    def fit_federated(self, client_X, client_y, edges, X_test, y_test, log_every=5):
        n_clients = len(client_X)
        client_bins = [assign_bins(X, edges) for X in client_X]

        pos = sum(float(y.sum()) for y in client_y)
        tot = sum(len(y) for y in client_y)
        self.base_score = float(np.log((pos + 1e-9) / (tot - pos + 1e-9)))

        client_raw_score = [np.full(len(y), self.base_score) for y in client_y]
        history = []
        for t in range(1, self.n_trees + 1):
            client_g, client_h = [], []
            for c in range(n_clients):
                p = sigmoid(client_raw_score[c])
                client_g.append(p - client_y[c])
                client_h.append(p * (1 - p))

            nodes = self._build_tree(client_bins, client_g, client_h, edges)
            self.trees.append(nodes)

            for c in range(n_clients):
                update = self._predict_tree_raw(nodes, client_X[c])
                client_raw_score[c] = client_raw_score[c] + self.learning_rate * update

            test_raw = self._predict_all(X_test)
            metrics = self._evaluate(test_raw, y_test)
            metrics["round"] = t
            history.append(metrics)
            if t % log_every == 0 or t == 1:
                log.info("Round %2d | acc=%.4f f1=%.4f roc_auc=%.4f",
                          t, metrics["accuracy"], metrics["f1"], metrics["roc_auc"])
        return history

    def fit_centralized(self, X, y, edges, X_test, y_test):
        return self.fit_federated([X], [y], edges, X_test, y_test, log_every=self.n_trees)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to the trust dataset (.xlsx or .csv)")
    ap.add_argument("--out", default="results_xgboost", help="Output directory")
    ap.add_argument("--xgb-model", default=None, help="Optional path to trust_model_xgb.pkl for a 3-way comparison")
    ap.add_argument("--xgb-scaler", default=None, help="Optional path to trust_scaler.pkl (required with --xgb-model)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out_dir / "federated_xgboost_histogram_simulation.log", mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s"))
    log.addHandler(fh)

    log.info("Loading dataset: %s", args.data)
    if str(args.data).endswith(".csv"):
        df = pd.read_csv(args.data)
    else:
        df = pd.read_excel(args.data)
    log.info("Loaded %d rows. Class balance: %s", len(df), df["trust_label"].value_counts().to_dict())

    X = build_trust_features(df)
    y = df["trust_label"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, df, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )
    log.info("Train: %d rows | Test: %d rows", len(X_train), len(X_test))

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    order = np.argsort(df_train["account_age_days"].to_numpy())
    client_chunks = np.array_split(order, N_CLIENTS)

    client_X, client_y = [], []
    for i, idx in enumerate(client_chunks):
        Xc, yc = random_oversample(X_train_s[idx], y_train[idx], random_state=RANDOM_STATE + i)
        client_X.append(Xc)
        client_y.append(yc)
        log.info("Client %d: %d local rows (positive rate %.2f, age range %.0f-%.0f days)",
                  i, len(yc), float(y_train[idx].mean()),
                  df_train["account_age_days"].to_numpy()[idx].min(),
                  df_train["account_age_days"].to_numpy()[idx].max())

    edges = compute_bin_edges(X_train_s, N_BINS)
    n_bins_per_feature = [len(e) - 1 for e in edges]

    log.info("Training federated histogram-boosted model (%d clients, %d trees, depth %d)...",
              N_CLIENTS, N_TREES, MAX_DEPTH)
    fed_model = FederatedHistogramBooster(n_bins_per_feature)
    fed_history = fed_model.fit_federated(client_X, client_y, edges, X_test_s, y_test, log_every=5)
    federated_metrics = fed_history[-1]
    log.info("Federated final: %s", federated_metrics)

    log.info("Training centralized baseline (same algorithm, unpartitioned data)...")
    X_train_bal, y_train_bal = random_oversample(X_train_s, y_train, random_state=RANDOM_STATE)
    central_model = FederatedHistogramBooster(n_bins_per_feature)
    central_history = central_model.fit_centralized(X_train_bal, y_train_bal, edges, X_test_s, y_test)
    central_metrics = central_history[-1]
    log.info("Centralized (same algorithm): %s", central_metrics)

    results = {
        "n_clients": N_CLIENTS,
        "n_trees": N_TREES,
        "max_depth": MAX_DEPTH,
        "learning_rate": LEARNING_RATE,
        "n_bins": N_BINS,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "federated_histogram_gbm": federated_metrics,
        "centralized_histogram_gbm": central_metrics,
        "convergence_history": fed_history,
    }

    if args.xgb_model and args.xgb_scaler:
        import joblib
        xgb_model = joblib.load(args.xgb_model)
        xgb_scaler = joblib.load(args.xgb_scaler)
        X_test_xgb = xgb_scaler.transform(X_test)
        y_pred = xgb_model.predict(X_test_xgb)
        y_proba = xgb_model.predict_proba(X_test_xgb)[:, 1]
        results["production_xgboost"] = {
            "accuracy":  round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall":    round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1":        round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc":   round(float(roc_auc_score(y_test, y_proba)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        log.info("Production XGBoost (reference): %s", results["production_xgboost"])

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    log.info("Wrote %s", out_dir / "metrics.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rounds = [h["round"] for h in fed_history]
    accs = [h["accuracy"] for h in fed_history]
    f1s = [h["f1"] for h in fed_history]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rounds, accs, marker="o", markersize=3, label="Test accuracy", color="#2E6F6E")
    ax.plot(rounds, f1s, marker="s", markersize=3, label="Test F1-score", color="#C97B3D")
    ax.axhline(central_metrics["accuracy"], linestyle="--", color="#2E6F6E", alpha=0.5,
               label="Centralized histogram-GBM accuracy")
    ax.set_xlabel("Federated round (tree)")
    ax.set_ylabel("Score")
    ax.set_title("Federated Histogram-GBM Trust Model Convergence (5 virtual clients)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "convergence.png", dpi=150)
    plt.close(fig)

    labels = ["Federated Histogram-GBM", "Centralized Histogram-GBM"]
    metric_sets = [federated_metrics, central_metrics]
    if "production_xgboost" in results:
        labels.append("Production XGBoost")
        metric_sets.append(results["production_xgboost"])

    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(metric_names))
    width = 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#2E6F6E", "#C97B3D", "#6C5B9E"]
    for i, (label, m) in enumerate(zip(labels, metric_sets)):
        vals = [m[k] for k in metric_names]
        ax.bar(x + i * width - (len(labels) - 1) * width / 2, vals, width, label=label, color=colors[i % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", " ").title() for n in metric_names])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Trust Model: Federated vs. Centralized Histogram-GBM vs. Production XGBoost")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=150)
    plt.close(fig)

    log.info("Wrote %s and %s", out_dir / "convergence.png", out_dir / "comparison.png")
    log.info("Done.")


if __name__ == "__main__":
    main()
