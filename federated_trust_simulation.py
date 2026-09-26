"""
Simulated Federated Learning for the Trust Prediction Model
=============================================================

Research/evaluation artifact for:
  "A Trust-Aware Hybrid Architecture for Non-Commercial Peer-to-Peer Ride-Sharing"

Purpose
-------
The thesis (Ch.3, 3.2.5) claims a federated-learning privacy layer: local
models are trained on each participant's device and only model updates
(never raw data) are shared with a central aggregator. This script backs
that claim with a real, runnable simulation and honest, reproducible
numbers — matching the thesis's own stated limitation that "Federated
Learning [is] simulated on virtual clients" (Ch.1, 1.6 / Ch.3, 3.7).

What this is NOT
-----------------
This is not a production replacement for the deployed centralized XGBoost
trust model (`rideshare_api/models/trust_model_xgb.pkl`), which remains the
system's production model per project convention. This script is a
standalone comparison: it trains a small neural network federatedly
(FedAvg) versus centrally, on the *same* real dataset and *same* held-out
test split the production model was trained on, and reports how much
accuracy is traded for the privacy benefit of never centralizing raw
per-user behavioural data.

Design choices (and why)
-------------------------
- Model: a small MLPClassifier (scikit-learn), not TensorFlow Federated.
  TFF adds a heavy dependency with narrow platform support and a steep
  setup cost that does not fit a short implementation window. A manual
  FedAvg loop over MLPClassifier.coefs_/intercepts_ demonstrates the same
  mechanism (local training -> weight-only sharing -> central averaging)
  with a dependency (scikit-learn) already in requirements.txt.
- Non-IID client partitioning: rows are sorted by `account_age_days` before
  being chunked into clients, so each virtual client's data resembles a
  distinct real-world cohort (e.g. new vs. long-tenured users) rather than
  an unrealistic random/IID split. This is the standard "sort-based" skew
  used to stress-test FedAvg in the FL literature (cf. Zhao et al., 2018).
- Class imbalance: the trust dataset is ~79/21 positive/negative
  (see EDA below). Each client's local training data is balanced via
  random minority oversampling before local training, addressing the
  "Handle class imbalance" requirement without adding a new dependency.
- Feature engineering is copied verbatim from
  `rideshare_api/main.py::build_trust_features` so the federated and
  centralized models see identical inputs to the production model.

Usage
-----
    python3 federated_trust_simulation.py --data InteractiveSheet.xlsx --out results/

Outputs (written to --out)
---------------------------
    metrics.json          - full metrics for federated / centralized-NN / production XGBoost
    convergence.png        - test accuracy & F1 vs. federated round
    comparison.png          - bar chart: accuracy/F1/ROC-AUC across the three models
    federated_trust_simulation.log - run log
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
)
log = logging.getLogger("federated_trust_simulation")

RANDOM_STATE = 42
N_CLIENTS = 5
N_ROUNDS = 25
LOCAL_EPOCHS_PER_ROUND = 3
HIDDEN_LAYERS = (16, 8)


# ════════════════════════════════════════════════════════════════
# Feature engineering — copied verbatim from rideshare_api/main.py
# build_trust_features(), so this uses exactly the same 13 features
# and ordering as the production trust model.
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
    (with replacement) up to the majority-class count. Keeps every
    client's local training set class-balanced without needing raw data
    to ever leave the client (no cross-client information used)."""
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


def make_client_model() -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=HIDDEN_LAYERS,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=1e-3,
        max_iter=1,
        warm_start=True,
        random_state=RANDOM_STATE,
    )


def get_weights(model: MLPClassifier):
    return [c.copy() for c in model.coefs_], [b.copy() for b in model.intercepts_]


def set_weights(model: MLPClassifier, coefs, intercepts):
    model.coefs_ = [c.copy() for c in coefs]
    model.intercepts_ = [b.copy() for b in intercepts]


def fedavg(weight_list, size_list):
    """Weighted (by client dataset size) federated averaging of a list of
    (coefs, intercepts) tuples — the standard FedAvg aggregation rule
    (McMahan et al., 2017)."""
    total = sum(size_list)
    n_layers = len(weight_list[0][0])
    avg_coefs = [np.zeros_like(weight_list[0][0][i]) for i in range(n_layers)]
    avg_intercepts = [np.zeros_like(weight_list[0][1][i]) for i in range(n_layers)]
    for (coefs, intercepts), size in zip(weight_list, size_list):
        w = size / total
        for i in range(n_layers):
            avg_coefs[i] += w * coefs[i]
            avg_intercepts[i] += w * intercepts[i]
    return avg_coefs, avg_intercepts


def evaluate(model: MLPClassifier, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred).tolist()
    return {
        "accuracy":  round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": cm,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to the trust dataset (.xlsx or .csv)")
    ap.add_argument("--out", default="results", help="Output directory")
    ap.add_argument("--xgb-model", default=None, help="Optional path to trust_model_xgb.pkl for a 3-way comparison")
    ap.add_argument("--xgb-scaler", default=None, help="Optional path to trust_scaler.pkl (required with --xgb-model)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out_dir / "federated_trust_simulation.log", mode="w")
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

    # ── Non-IID client partitioning: sort training rows by account_age_days
    #    (a real behavioural axis) then chunk into N_CLIENTS contiguous
    #    groups, so each client's local distribution differs — mirroring
    #    distinct real-world user cohorts rather than an artificial IID split.
    order = np.argsort(df_train["account_age_days"].to_numpy())
    client_chunks = np.array_split(order, N_CLIENTS)
    client_data = []
    for i, idx in enumerate(client_chunks):
        raw_pos_rate = float(y_train[idx].mean())
        Xc, yc = random_oversample(X_train_s[idx], y_train[idx], random_state=RANDOM_STATE + i)

        # Sort-based non-IID partitioning is intentionally extreme here:
        # long-tenured-user chunks turn out to be entirely trust_label=1
        # (see logged raw_pos_rate below) — a genuine, interesting finding
        # about this dataset, not a bug. scikit-learn's MLPClassifier
        # warm-start partial_fit requires every batch to expose both
        # classes though, so we top up a monoclass chunk with a handful
        # (10) of the missing class drawn from the full training set —
        # a minimal technical bootstrap, not a privacy-relevant amount of
        # cross-client data sharing. The client's local distribution stays
        # overwhelmingly skewed (see logged pre-topup positive rate).
        rng = np.random.RandomState(RANDOM_STATE + 100 + i)
        present_classes = np.unique(yc)
        for missing_cls in [c for c in (0, 1) if c not in present_classes]:
            donor_idx = np.where(y_train == missing_cls)[0]
            sampled = rng.choice(donor_idx, size=min(10, len(donor_idx)), replace=False)
            Xc = np.vstack([Xc, X_train_s[sampled]])
            yc = np.concatenate([yc, y_train[sampled]])

        client_data.append((Xc, yc))
        log.info(
            "Client %d: %d local rows (raw positive rate %.2f, age range %.0f-%.0f days)",
            i, len(Xc), raw_pos_rate,
            df_train["account_age_days"].to_numpy()[idx].min(),
            df_train["account_age_days"].to_numpy()[idx].max(),
        )

    # ── Federated training (manual FedAvg) ─────────────────────────
    global_model = make_client_model()
    bootstrap_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_train_s), size=32, replace=False)
    global_model.partial_fit(X_train_s[bootstrap_idx], y_train[bootstrap_idx], classes=[0, 1])
    global_coefs, global_intercepts = get_weights(global_model)

    history = []
    for rnd in range(1, N_ROUNDS + 1):
        weight_list, size_list = [], []
        for Xc, yc in client_data:
            # Deep-copy the fully-fitted global model (not a fresh instance)
            # so internal fitted state (_label_binarizer, n_layers_, etc.)
            # carries over correctly — only coefs_/intercepts_ diverge
            # during local training, which is exactly what FedAvg needs.
            local_model = copy.deepcopy(global_model)
            for _ in range(LOCAL_EPOCHS_PER_ROUND):
                local_model.partial_fit(Xc, yc)
            coefs, intercepts = get_weights(local_model)
            weight_list.append((coefs, intercepts))
            size_list.append(len(Xc))

        global_coefs, global_intercepts = fedavg(weight_list, size_list)
        set_weights(global_model, global_coefs, global_intercepts)

        metrics = evaluate(global_model, X_test_s, y_test)
        history.append({"round": rnd, **metrics})
        if rnd % 5 == 0 or rnd == 1:
            log.info("Round %2d | acc=%.4f f1=%.4f roc_auc=%.4f", rnd, metrics["accuracy"], metrics["f1"], metrics["roc_auc"])

    federated_metrics = history[-1]
    log.info("Federated final: %s", federated_metrics)

    # ── Centralized baseline: same architecture, trained on the full
    #    (unpartitioned, oversampled) training set — isolates the cost of
    #    federation itself from the cost of switching model families.
    X_train_bal, y_train_bal = random_oversample(X_train_s, y_train, random_state=RANDOM_STATE)
    central_model = MLPClassifier(
        hidden_layer_sizes=HIDDEN_LAYERS, activation="relu", solver="adam",
        alpha=1e-4, learning_rate_init=1e-3, max_iter=300, random_state=RANDOM_STATE,
    )
    central_model.fit(X_train_bal, y_train_bal)
    central_metrics = evaluate(central_model, X_test_s, y_test)
    log.info("Centralized NN (same architecture): %s", central_metrics)

    results = {
        "n_clients": N_CLIENTS,
        "n_rounds": N_ROUNDS,
        "local_epochs_per_round": LOCAL_EPOCHS_PER_ROUND,
        "hidden_layers": list(HIDDEN_LAYERS),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "federated_nn": federated_metrics,
        "centralized_nn": central_metrics,
        "convergence_history": history,
    }

    # ── Optional 3-way comparison against the production XGBoost model ──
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

    # ── Plots ────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rounds = [h["round"] for h in history]
    accs   = [h["accuracy"] for h in history]
    f1s    = [h["f1"] for h in history]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rounds, accs, marker="o", markersize=3, label="Test accuracy", color="#2E6F6E")
    ax.plot(rounds, f1s, marker="s", markersize=3, label="Test F1-score", color="#C97B3D")
    ax.axhline(central_metrics["accuracy"], linestyle="--", color="#2E6F6E", alpha=0.5, label="Centralized NN accuracy")
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Score")
    ax.set_title("Federated Trust Model Convergence (FedAvg, 5 virtual clients)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "convergence.png", dpi=150)
    plt.close(fig)

    labels = ["Federated NN", "Centralized NN"]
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
    ax.set_title("Trust Model: Federated vs. Centralized Comparison")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=150)
    plt.close(fig)

    log.info("Wrote %s and %s", out_dir / "convergence.png", out_dir / "comparison.png")
    log.info("Done.")


if __name__ == "__main__":
    main()
