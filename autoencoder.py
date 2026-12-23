#!/usr/bin/env python3
"""Autoencoder anomaly detector.

This is an autoencoder implemented with sklearn's MLPRegressor. The bottleneck
layer (3 neurons) forces compression; reconstruction error is the anomaly
score. This is mathematically equivalent to a PyTorch autoencoder and avoids a
heavy dependency for a 5-feature problem.

Trained only on normal + evening_spike rows, like Isolation Forest.
"""

import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor

MODEL_PATH = "autoencoder.joblib"


def build_model():
    return MLPRegressor(
        hidden_layer_sizes=(8, 3, 8),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
    )


def train(X_normal):
    """Fit the autoencoder to reconstruct normal traffic (input = target)."""
    model = build_model()
    model.fit(X_normal, X_normal)
    return model


def reconstruction_error(model, X):
    """Mean squared error per row between input and reconstruction."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    reconstructed = model.predict(X)
    return np.mean((X - reconstructed) ** 2, axis=1)


def compute_threshold(model, X_normal):
    """95th percentile of normal reconstruction error."""
    return float(np.percentile(reconstruction_error(model, X_normal), 95))


def save(model, threshold, path=MODEL_PATH):
    joblib.dump({"model": model, "threshold": threshold}, path)


def load(path=MODEL_PATH):
    saved = joblib.load(path)
    return saved["model"], saved["threshold"]


def predict(model, threshold, features):
    """Return (is_anomaly, error). A 1D input returns scalars."""
    single = np.ndim(features) == 1
    error = reconstruction_error(model, features)
    is_anomaly = error > threshold
    if single:
        return bool(is_anomaly[0]), float(error[0])
    return is_anomaly, error


if __name__ == "__main__":
    from train import generate_synthetic, metrics, split_data

    X, y = generate_synthetic(5000, seed=42)
    X_train, y_train, X_test, y_test = split_data(X, y)
    X_normal_train = X_train[y_train == 0]

    model = train(X_normal_train)
    threshold = compute_threshold(model, X_normal_train)
    y_pred, errors = predict(model, threshold, X_test)
    result = metrics(y_test, y_pred.astype(int))

    print(f"Autoencoder threshold (95th percentile): {threshold:.6f}")
    print(
        f"detection={result['detection_rate']:.3f}  "
        f"FP={result['false_positive_rate']:.3f}  "
        f"precision={result['precision']:.3f}  F1={result['f1']:.3f}  "
        f"n_test={len(y_test)}"
    )
    save(model, threshold)
    print(f"Saved {MODEL_PATH}")
