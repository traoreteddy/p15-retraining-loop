import numpy as np
import pytest

from retrain_loop.cost import best_threshold, business_cost, evaluate


def test_business_cost_counts_fn_and_fp():
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.9, 0.1, 0.8, 0.2])
    assert business_cost(y, proba, 0.5, fn=10, fp=1) == pytest.approx((10 + 1) / 4)


def test_business_cost_weights():
    y = np.array([1, 0])
    proba = np.array([0.1, 0.9])
    assert business_cost(y, proba, 0.5, 10, 1, weights=[3, 1]) == pytest.approx(31 / 4)


def test_best_threshold_separates_perfect_scores():
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.7, 0.8])
    threshold, cost = best_threshold(y, proba, 10, 1)
    assert 0.2 < threshold <= 0.7
    assert cost == 0


def test_evaluate_fairness_gap():
    y = np.array([0, 1, 0, 1])
    proba = np.array([0.9, 0.9, 0.1, 0.1])
    out = evaluate(y, proba, 0.5, 10, 1, age=[25, 25, 50, 50])
    assert out["refusal_young"] == 1.0
    assert out["refusal_others"] == 0.0
    assert out["fairness_gap"] == 1.0
