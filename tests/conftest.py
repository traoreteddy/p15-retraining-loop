import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
import yaml

from retrain_loop.config import load_params, paths
from retrain_loop.model import ScoringModel

FEATURES = ["f_signal", "f_noise"]


def synthetic(n, seed, signal=1.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    logit = -2.4 + 1.8 * signal * x
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame(
        {
            "f_signal": x,
            "f_noise": rng.normal(size=n),
            "AGE_ANNEES": rng.uniform(20, 70, n),
            "TARGET": y,
        }
    )


@pytest.fixture
def project(tmp_path, monkeypatch):
    params = load_params()
    params["split"]["recent_window"] = 2
    params["promotion"]["max_fairness_gap_increase"] = 0.2
    params["model"].update({"n_estimators": 40, "recent_weight": 1.0})
    params["triggers"].update(
        {"key_features": 2, "min_labels": 100, "max_cycles_without_retrain": 1}
    )
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params))
    p = paths(tmp_path)

    train = synthetic(4000, 1)
    shuffled = np.random.default_rng(0).permutation(train["TARGET"].to_numpy())
    booster = xgb.train(
        {"objective": "binary:logistic", "max_depth": 2},
        xgb.DMatrix(train[FEATURES].to_numpy(), label=shuffled),
        num_boost_round=5,
    )
    ScoringModel(booster, FEATURES, 0.5, {"name": "test"}).save(p.champion_v1, FEATURES)

    p.processed.mkdir(parents=True)
    p.production.mkdir(parents=True)
    train.to_parquet(p.processed / "train.parquet")
    synthetic(2000, 2).to_parquet(p.processed / "holdout.parquet")
    for month in range(1, 4):
        synthetic(1500, 10 + month).assign(month=month).to_parquet(
            p.production / f"batch_{month:02d}.parquet"
        )
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    return p, params
