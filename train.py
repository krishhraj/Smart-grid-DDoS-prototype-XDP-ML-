#!/usr/bin/env python3
"""Synthetic data generation, training and evaluation for the DDoS prototype.

The 5-feature vector is shared by every model and by agent.py:

    [pps_total, pps_max_source, syn_ratio, avg_pkt_size, distinct_sources]

The key lesson encoded in the synthetic data is that an evening spike has
HIGH volume but a normal packet profile (low SYN ratio, normal packet size,
known source set), while a SYN flood has high volume AND an abnormal packet
profile. The unsupervised models therefore must not simply learn "high PPS =
attack".
"""

import argparse
import os
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split

FEATURE_NAMES = [
    "pps_total",
    "pps_max_source",
    "syn_ratio",
    "avg_pkt_size",
    "distinct_sources",
]

# (pps_total, pps_max_source, syn_ratio, avg_pkt_size, distinct_sources)
NORMAL_RANGES = [(500, 3000), (5, 30), (0.01, 0.05), (200, 500), (50, 200)]
SPIKE_RANGES = [(8000, 20000), (10, 40), (0.01, 0.05), (200, 500), (50, 200)]
ATTACK_RANGES = [(20000, 80000), (1000, 10000), (0.70, 0.95), (60, 80), (500, 5000)]

CLASS_SPECS = [
    ("normal", 0, NORMAL_RANGES),
    ("evening_spike", 0, SPIKE_RANGES),
    ("attack_syn_flood", 1, ATTACK_RANGES),
]


def _sample_class(rng, ranges, count):
    """Uniform samples from the class ranges plus small Gaussian noise."""
    data = np.empty((count, len(ranges)), dtype=float)
    for column, (low, high) in enumerate(ranges):
        data[:, column] = rng.uniform(low, high, count)
        data[:, column] += rng.normal(0.0, 0.01 * (high - low), count)
    return np.clip(data, 0.0, None)


def generate_synthetic(n=5000, seed=42):
    """Return (X, y) with a balanced mix of the three traffic classes."""
    rng = np.random.default_rng(seed)
    counts = [n // len(CLASS_SPECS)] * len(CLASS_SPECS)
    for i in range(n - sum(counts)):
        counts[i] += 1

    features, labels = [], []
    for (_, label, ranges), count in zip(CLASS_SPECS, counts):
        features.append(_sample_class(rng, ranges, count))
        labels.append(np.full(count, label, dtype=int))

    X = np.vstack(features)
    y = np.concatenate(labels)
    order = rng.permutation(len(y))
    return X[order], y[order]


def split_data(X, y, random_state=42):
    """Deterministic 80/20 split, shared by train.py and compare.py.

    Returns (X_train, y_train, X_test, y_test).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    return X_train, y_train, X_test, y_test


def train_iforest(X_normal):
    """Isolation Forest trained only on normal + evening_spike rows."""
    model = IsolationForest(
        n_estimators=100, contamination=0.05, random_state=42, n_jobs=1
    )
    model.fit(X_normal)
    return model


def metrics(y_true, y_pred):
    """Detection rate (= recall), false-positive rate, precision, recall, F1."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "detection_rate": recall,
        "false_positive_rate": fp / max(1, fp + tn),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
    }


def print_metrics(name, result, n_test, train_seconds):
    print(
        f"{name:12s} detection={result['detection_rate']:.3f}  "
        f"FP={result['false_positive_rate']:.3f}  "
        f"precision={result['precision']:.3f}  "
        f"F1={result['f1']:.3f}  "
        f"train={train_seconds:.2f}s  n_test={n_test}"
    )


def load_cic(path):
    """Load a small CIC-DDoS2019 CSV sample and map it to the 5 features.

    CIC rows are per-flow records, not one-second aggregates. Therefore:
      * distinct_sources is approximated as 1 per row
      * pps_max_source is approximated as pps_total
    These approximations are documented in the report as a secondary check
    only; the synthetic split remains the primary evaluation.
    """
    import pandas as pd

    df = pd.read_csv(path, low_memory=False)
    pps = pd.to_numeric(df["Flow Packets/s"], errors="coerce")
    fwd = pd.to_numeric(df["Total Fwd Packets"], errors="coerce")
    syn = pd.to_numeric(df["SYN Flag Count"], errors="coerce")
    size = pd.to_numeric(df["Packet Length Mean"], errors="coerce")

    X = np.column_stack(
        [
            pps.to_numpy(),
            pps.to_numpy(),                       # approximate
            (syn / fwd.clip(lower=1)).to_numpy(),
            size.to_numpy(),
            np.ones(len(df)),                     # approximate
        ]
    )
    labels = df["Label"].astype(str).str.strip().str.upper()
    y = (labels != "BENIGN").to_numpy(dtype=int)

    valid = np.isfinite(X).all(axis=1)
    return X[valid], y[valid]


def main():
    parser = argparse.ArgumentParser(description="Train anomaly detectors on synthetic traffic")
    parser.add_argument(
        "--model",
        choices=["iforest", "autoencoder", "xgboost", "all"],
        default="iforest",
        help="which model to train (default: iforest)",
    )
    parser.add_argument(
        "--cic",
        metavar="CSV",
        help="optional CIC-DDoS2019 sample for a secondary evaluation",
    )
    args = parser.parse_args()

    os.chdir(Path(__file__).resolve().parent)

    X, y = generate_synthetic(5000, seed=42)
    X_train, y_train, X_test, y_test = split_data(X, y)
    X_normal_train = X_train[y_train == 0]

    print(f"Features: {', '.join(FEATURE_NAMES)}")
    print(
        f"Train rows: {len(X_train)} "
        f"({len(X_normal_train)} normal/spike for unsupervised models)  "
        f"Test rows: {len(X_test)}"
    )

    wanted = ["iforest", "autoencoder", "xgboost"] if args.model == "all" else [args.model]
    trained = {}

    for name in wanted:
        print()
        if name == "iforest":
            start = time.perf_counter()
            model = train_iforest(X_normal_train)
            train_seconds = time.perf_counter() - start
            y_pred = (model.predict(X_test) == -1).astype(int)
            print_metrics("iforest", metrics(y_test, y_pred), len(X_test), train_seconds)
            joblib.dump(model, "model.joblib")
            print("Saved model.joblib")
            trained[name] = (model, None)

        elif name == "autoencoder":
            try:
                import autoencoder
            except ImportError as exc:
                print(f"Skipping autoencoder: {exc}")
                continue
            start = time.perf_counter()
            model = autoencoder.train(X_normal_train)
            threshold = autoencoder.compute_threshold(model, X_normal_train)
            train_seconds = time.perf_counter() - start
            y_pred, _ = autoencoder.predict(model, threshold, X_test)
            print_metrics("autoencoder", metrics(y_test, y_pred), len(X_test), train_seconds)
            autoencoder.save(model, threshold)
            print(f"Saved autoencoder.joblib (threshold={threshold:.6f})")
            trained[name] = (model, threshold)

        else:
            try:
                import xgboost_model
            except ImportError as exc:
                print(f"Skipping xgboost: {exc}")
                continue
            start = time.perf_counter()
            model = xgboost_model.train(X_train, y_train)
            train_seconds = time.perf_counter() - start
            y_pred, _ = xgboost_model.predict(model, X_test)
            print_metrics("xgboost", metrics(y_test, y_pred), len(X_test), train_seconds)
            xgboost_model.save(model)
            print("Saved xgboost_model.json")
            importance = xgboost_model.feature_importance(model)
            for feature, value in importance.items():
                print(f"  {feature:18s} {value:.4f}")
            trained[name] = (model, None)

    if args.cic:
        print("\nSecondary check on CIC-DDoS2019 sample:")
        X_cic, y_cic = load_cic(args.cic)
        for name, (model, threshold) in trained.items():
            if name == "iforest":
                y_pred = (model.predict(X_cic) == -1).astype(int)
            elif name == "autoencoder":
                y_pred, _ = autoencoder.predict(model, threshold, X_cic)
            else:
                y_pred, _ = xgboost_model.predict(model, X_cic)
            print_metrics(f"CIC {name}", metrics(y_cic, y_pred), len(y_cic), 0.0)


if __name__ == "__main__":
    main()
