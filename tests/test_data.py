import numpy as np
import pandas as pd

from retrain_loop.data import allocate_batches, simulate_month

SIM = {
    "ext_source_3_outage": {"from_month": 2, "missing_share": 0.5},
    "young_population_shift": {"from_month": 2, "age_max": 30, "young_share": 0.4},
    "concept_drift": {
        "from_month": 3,
        "segment_column": "AMT_ANNUITY",
        "quantile": 0.75,
        "default_rate": 0.5,
    },
    "inflation": {"from_month": 2, "factor": 1.1, "columns": ["AMT_ANNUITY"]},
}


def frame(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "EXT_SOURCE_1": rng.random(n),
            "EXT_SOURCE_2": rng.random(n),
            "EXT_SOURCE_3": rng.random(n),
            "AMT_ANNUITY": rng.uniform(1000, 5000, n),
            "AGE_ANNEES": rng.uniform(20, 70, n),
            "TARGET": (rng.random(n) < 0.08).astype(int),
        }
    )


def test_month_one_is_untouched():
    df = frame()
    out = simulate_month(df, 1, SIM, 0)
    pd.testing.assert_frame_equal(out.drop(columns="month"), df)


def test_outage_and_inflation():
    df = frame()
    out = simulate_month(df, 2, SIM, 0)
    assert 0.45 < out["EXT_SOURCE_3"].isna().mean() < 0.55
    assert np.allclose(out["AMT_ANNUITY"], df["AMT_ANNUITY"] * 1.1)
    assert out["EXT_SOURCE_NB_NAN"].max() == 1


def test_concept_drift_raises_default_rate_in_segment():
    out = simulate_month(frame(), 3, SIM, 0)
    segment = out["AMT_ANNUITY"] >= out["AMT_ANNUITY"].quantile(0.75)
    assert 0.4 < out.loc[segment, "TARGET"].mean() < 0.6
    assert out.loc[~segment, "TARGET"].mean() < 0.12


def test_batches_follow_quotas_without_overlap():
    pool = frame(10000)
    batches = allocate_batches(pool, 3, 1000, SIM, 0)
    assert all(len(b) == 1000 for b in batches)
    assert (batches[1]["AGE_ANNEES"] < 30).mean() == 0.4
    ids = np.concatenate([b.index.to_numpy() for b in batches])
    assert len(set(ids)) == len(ids)
