#!/usr/bin/env python3
"""XGBoost supervised baseline.

XGBoost is the supervised baseline. Unlike Isolation Forest and the autoencoder,
it is trained on labeled attack data. In a real deployment attack labels may not
be available, which is why the unsupervised models are the primary contribution
and XGBoost is the comparison.
"""

import warnings

import numpy as np
import xgboost as xgb

# xgboost 2.x ignores use_label_encoder but prints a long warning; the
# parameter is kept for compatibility with older xgboost versions.
warnings.filterwarnings("ignore", category=UserWarning, module=r"xgboost.*")

FEATURE_NAMES = [
    "pps_total",
    "pps_max_source",
    "syn_ratio",
    "avg_pkt_size",
    "distinct_sources",
]
MODEL_PATH = "xgboost_model.json"


def build_model():
    return xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        objective="binary:logistic",
        random_state=42,
        eval_metric="logloss",
        use_label_encoder=False,
    )


def train(X_all, y_all):
    """Fit on all labeled rows (normal/spike = 0, attack = 1)."""
    model = build_model()
    model.fit(np.asarray(X_all, dtype=float), np.asarray(y_all, dtype=int))
    return model


def save(model, path=MODEL_PATH):
    model.save_model(path)


def load(path=MODEL_PATH):
    model = xgb.XGBClassifier()
    model.load_model(path)
    return model


def predict(model, features):
    """Return (is_anomaly, attack_probability). A 1D input returns scalars."""
    single = np.ndim(features) == 1
    X = np.atleast_2d(np.asarray(features, dtype=float))
    probability = model.predict_proba(X)[:, 1]
    is_anomaly = probability >= 0.5
    if single:
        return bool(is_anomaly[0]), float(probability[0])
    return is_anomaly, probability


def feature_importance(model):
    return {
        name: float(value)
        for name, value in zip(FEATURE_NAMES, model.feature_importances_)
    }


if __name__ == "__main__":
    from train import generate_synthetic, metrics, split_data

    X, y = generate_synthetic(5000, seed=42)
    X_train, y_train, X_test, y_test = split_data(X, y)

    model = train(X_train, y_train)
    y_pred, _ = predict(model, X_test)
    result = metrics(y_test, y_pred.astype(int))

    print(
        f"detection={result['detection_rate']:.3f}  "
        f"FP={result['false_positive_rate']:.3f}  "
        f"precision={result['precision']:.3f}  F1={result['f1']:.3f}  "
        f"n_test={len(y_test)}"
    )
    print("\nFeature importance:")
    for name, value in sorted(feature_importance(model).items(), key=lambda kv: -kv[1]):
        print(f"  {name:18s} {value:.4f}")

    save(model)
    print(f"\nSaved {MODEL_PATH}")
