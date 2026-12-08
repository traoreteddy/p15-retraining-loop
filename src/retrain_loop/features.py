from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "TARGET"
EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
EPS = 1e-6


def load_features(meta_path: Path) -> list[str]:
    return json.loads(meta_path.read_text())["features"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Reprise à l'identique du FeatureEngineer du P6."""
    x = df.copy()
    ext = x[EXT]
    x["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    x["EXT_SOURCE_MIN"] = ext.min(axis=1)
    x["EXT_SOURCE_STD"] = ext.std(axis=1)
    x["EXT_SOURCE_NB_NAN"] = ext.isna().sum(axis=1)
    x["CREDIT_ANNUITY_RATIO"] = x["AMT_CREDIT"] / (x["AMT_ANNUITY"] + EPS)
    x["CREDIT_GOODS_RATIO"] = x["AMT_CREDIT"] / (x["AMT_GOODS_PRICE"] + EPS)
    x["AGE_ANNEES"] = -x["DAYS_BIRTH"] / 365.25
    x["ID_PUBLISH_AGE_RATIO"] = x["DAYS_ID_PUBLISH"] / x["DAYS_BIRTH"]
    x["PREV_REFUSED_RATIO"] = x["PREV_REFUSED_COUNT"] / (x["PREV_COUNT"] + EPS)
    return x


def refresh_ext_source(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    ext = x[EXT]
    x["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    x["EXT_SOURCE_MIN"] = ext.min(axis=1)
    x["EXT_SOURCE_STD"] = ext.std(axis=1)
    x["EXT_SOURCE_NB_NAN"] = ext.isna().sum(axis=1).astype(np.float64)
    return x
