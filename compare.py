#!/usr/bin/env python3
"""Train all three detectors on the same split and save the comparison table.

This is the single source of truth for the model-comparison numbers in the
report. Run it after adding/changing models:

    python3 compare.py

Outputs:
    results/model_comparison.csv
    results/feature_importance.csv
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import autoencoder
from train import generate_synthetic, metrics, split_data, train_iforest

try:
    import xgboost_model
except ImportError:  # xgboost is optional; the other two models still run
    xgboost_model = None


def make_split():
    """One deterministic split shared by all three models."""
    X, y = generate_synthetic(5000, seed=42)
    X_train, y_train, X_test, y_test = split_data(X, y, random_state=42)
    X_normal_train = X_train[y_train == 0]
    return X_normal_train, X_train, y_train, X_test, y_test


def evaluate(y_true, y_pred):
    """Shared evaluation function: detection rate, FPR, precision, recall, F1."""
    result = metrics(y_true, y_pred)
    return result


def main():
    os.chdir(Path(__file__).resolve().parent)
    X_normal_train, X_all_train, y_all_train, X_test, y_test = make_split()

    print(
        f"Shared split: {len(X_all_train)} train rows "
        f"({len(X_normal_train)} normal/spike), {len(X_test)} test rows"
    )
    print("Unsupervised models train only on normal+spike; XGBoost sees labels.\n")

    rows = []

    # 1. Isolation Forest (unsupervised)
    start = time.perf_counter()
    iforest = train_iforest(X_normal_train)
    iforest_seconds = time.perf_counter() - start
    iforest_pred = (iforest.predict(X_test) == -1).astype(int)
    result = evaluate(y_test, iforest_pred)
    rows.append({"model": "isolation_forest", **result, "training_time_s": iforest_seconds})

    # 2. Autoencoder (unsupervised)
    start = time.perf_counter()
    ae_model = autoencoder.train(X_normal_train)
    ae_threshold = autoencoder.compute_threshold(ae_model, X_normal_train)
    ae_seconds = time.perf_counter() - start
    ae_pred, _ = autoencoder.predict(ae_model, ae_threshold, X_test)
    result = evaluate(y_test, ae_pred.astype(int))
    rows.append({"model": "autoencoder", **result, "training_time_s": ae_seconds})

    # 3. XGBoost (supervised)
    importance = None
    if xgboost_model is not None:
        start = time.perf_counter()
        xgb_model = xgboost_model.train(X_all_train, y_all_train)
        xgb_seconds = time.perf_counter() - start
        xgb_pred, _ = xgboost_model.predict(xgb_model, X_test)
        result = evaluate(y_test, xgb_pred.astype(int))
        rows.append({"model": "xgboost", **result, "training_time_s": xgb_seconds})
        importance = xgboost_model.feature_importance(xgb_model)
    else:
        print("WARNING: xgboost is not installed; skipping the supervised baseline.")

    columns = [
        "model",
        "detection_rate",
        "false_positive_rate",
        "precision",
        "recall",
        "f1",
        "training_time_s",
    ]
    table = pd.DataFrame(rows, columns=columns)

    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nTargets: detection >= 0.90, false-positive rate <= 0.05")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    table.to_csv(results_dir / "model_comparison.csv", index=False)
    print(f"\nSaved {results_dir / 'model_comparison.csv'}")

    if importance:
        importance_table = pd.DataFrame(
            sorted(importance.items(), key=lambda item: -item[1]),
            columns=["feature", "importance"],
        )
        importance_table.to_csv(results_dir / "feature_importance.csv", index=False)
        print(f"Saved {results_dir / 'feature_importance.csv'}")


if __name__ == "__main__":
    main()
