from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import roc_auc_score

GRID = np.round(np.linspace(0.01, 0.99, 99), 2)


def business_cost(
    y: ArrayLike,
    proba: ArrayLike,
    threshold: float,
    fn: float,
    fp: float,
    weights: ArrayLike | None = None,
) -> float:
    y = np.asarray(y)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    pred = np.asarray(proba) >= threshold
    n_fn = w[(~pred) & (y == 1)].sum()
    n_fp = w[pred & (y == 0)].sum()
    return float((fn * n_fn + fp * n_fp) / w.sum())


def best_threshold(
    y: ArrayLike, proba: ArrayLike, fn: float, fp: float, weights: ArrayLike | None = None
) -> tuple[float, float]:
    costs = [business_cost(y, proba, t, fn, fp, weights) for t in GRID]
    i = int(np.argmin(costs))
    return float(GRID[i]), float(costs[i])


def evaluate(
    y: ArrayLike,
    proba: ArrayLike,
    threshold: float,
    fn: float,
    fp: float,
    age: ArrayLike | None = None,
    young_max: float = 30,
) -> dict[str, float]:
    y, proba = np.asarray(y), np.asarray(proba)
    refused = proba >= threshold
    out = {
        "auc": float(roc_auc_score(y, proba)),
        "cost": business_cost(y, proba, threshold, fn, fp),
        "refusal_rate": float(refused.mean()),
        "recall_default": float(refused[y == 1].mean()) if (y == 1).any() else float("nan"),
    }
    if age is not None:
        young = np.asarray(age) < young_max
        if young.any() and (~young).any():
            out["refusal_young"] = float(refused[young].mean())
            out["refusal_others"] = float(refused[~young].mean())
            out["fairness_gap"] = out["refusal_young"] - out["refusal_others"]
    return out
