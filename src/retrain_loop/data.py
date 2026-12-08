from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from retrain_loop.config import Paths
from retrain_loop.features import EXT, TARGET, engineer, refresh_ext_source


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def simulate_month(batch: pd.DataFrame, month: int, sim: dict[str, Any], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + month)
    out = batch.copy()
    outage = sim["ext_source_3_outage"]
    if month >= outage["from_month"]:
        mask = rng.random(len(out)) < outage["missing_share"]
        out.loc[mask, "EXT_SOURCE_3"] = np.nan
        out = refresh_ext_source(out)
    infl = sim["inflation"]
    if month >= infl["from_month"]:
        cols = [c for c in infl["columns"] if c in out.columns]
        out[cols] = out[cols] * infl["factor"]
    concept = sim.get("concept_drift")
    if concept and month >= concept["from_month"]:
        col = concept["segment_column"]
        segment = out[col] >= out[col].quantile(concept["quantile"])
        current = out.loc[segment, TARGET].mean()
        flip_p = max(0.0, (concept["default_rate"] - current) / (1 - current))
        flip = segment & (out[TARGET] == 0) & (rng.random(len(out)) < flip_p)
        out.loc[flip, TARGET] = 1
    out["month"] = month
    return out


def allocate_batches(
    pool: pd.DataFrame, n_batches: int, batch_size: int, sim: dict[str, Any], seed: int
) -> list[pd.DataFrame]:
    rng = np.random.default_rng(seed)
    shift = sim["young_population_shift"]
    is_young = pool["AGE_ANNEES"] < shift["age_max"]
    young = list(rng.permutation(pool.index[is_young]))
    others = list(rng.permutation(pool.index[~is_young]))
    base_share = float(is_young.mean())
    batches = []
    for month in range(1, n_batches + 1):
        share = shift["young_share"] if month >= shift["from_month"] else base_share
        n_young = round(batch_size * share)
        if n_young > len(young) or batch_size - n_young > len(others):
            raise ValueError("réservoir de production insuffisant pour ce scénario")
        idx = young[:n_young] + others[: batch_size - n_young]
        young, others = young[n_young:], others[batch_size - n_young :]
        batches.append(pool.loc[idx].sample(frac=1, random_state=seed + month))
    return batches


def prepare(p: Paths, params: dict[str, Any], features: list[str]) -> dict[str, Any]:
    seed, split = params["seed"], params["split"]
    df = engineer(pd.read_parquet(p.raw))
    data = df[[*features, TARGET]].reset_index(drop=True)
    train, test = train_test_split(
        data, test_size=split["test_size"], stratify=data[TARGET], random_state=seed
    )
    holdout, pool = train_test_split(
        test, train_size=split["holdout_share"], stratify=test[TARGET], random_state=seed
    )
    p.processed.mkdir(parents=True, exist_ok=True)
    p.production.mkdir(parents=True, exist_ok=True)
    train.to_parquet(p.processed / "train.parquet")
    holdout.to_parquet(p.processed / "holdout.parquet")
    summary: dict[str, Any] = {"train": len(train), "holdout": len(holdout), "batches": []}
    for month, batch in enumerate(
        allocate_batches(pool, split["n_batches"], split["batch_size"], params["simulation"], seed),
        start=1,
    ):
        batch = simulate_month(batch, month, params["simulation"], seed)
        batch.to_parquet(p.production / f"batch_{month:02d}.parquet")
        summary["batches"].append(
            {
                "month": month,
                "rows": len(batch),
                "default_rate": round(float(batch[TARGET].mean()), 4),
                "young_share": round(float((batch["AGE_ANNEES"] < 30).mean()), 4),
                "ext_source_3_missing": round(float(batch[EXT[2]].isna().mean()), 4),
            }
        )
    return summary


def load_batch(p: Paths, month: int) -> pd.DataFrame:
    return pd.read_parquet(p.production / f"batch_{month:02d}.parquet")


def split_batch(
    batch: pd.DataFrame, eval_share: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit_part, eval_part = train_test_split(
        batch, test_size=eval_share, stratify=batch[TARGET], random_state=seed
    )
    return fit_part, eval_part
