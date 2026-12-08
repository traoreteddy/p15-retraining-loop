import numpy as np
import pandas as pd

from retrain_loop.drift import drift_report, psi


def test_psi_is_small_for_same_distribution():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=5000))
    b = pd.Series(rng.normal(size=5000))
    assert psi(a, b) < 0.02


def test_psi_detects_missing_values_increase():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=5000))
    b = a.copy()
    b[:2500] = np.nan
    assert psi(a, b) > 0.25


def test_drift_report_flags_key_feature():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(size=3000)})
    cur = ref.copy()
    cur["a"] = cur["a"] + 2
    report = drift_report(ref, cur, ["a", "b"], 0.1, 0.6, key_features=["a"])
    assert report["key_features_drifted"] == ["a"]
    assert report["n_drifted"] == 1
    assert not report["dataset_drift"]
