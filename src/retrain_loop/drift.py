from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref, cur = reference.astype(float), current.astype(float)
    ref_nn, cur_nn = ref.dropna(), cur.dropna()
    if len(ref_nn) < 10 or len(cur_nn) < 10:
        return float("nan")
    edges = np.unique(np.quantile(ref_nn, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.unique(np.concatenate([edges, edges + 1e-9]))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.append(np.histogram(ref_nn, bins=edges)[0], ref.isna().sum()).astype(float)
    cur_counts = np.append(np.histogram(cur_nn, bins=edges)[0], cur.isna().sum()).astype(float)
    ref_p = np.clip(ref_counts / ref_counts.sum(), 1e-6, None)
    cur_p = np.clip(cur_counts / cur_counts.sum(), 1e-6, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
    psi_alert: float,
    drift_share: float,
    key_features: list[str] | None = None,
    psi_key_alert: float = 0.25,
) -> dict[str, Any]:
    rows = []
    for c in columns:
        ref, cur = reference[c].astype(float), current[c].astype(float)
        p_value = float("nan")
        if ref.notna().sum() >= 10 and cur.notna().sum() >= 10:
            p_value = float(stats.ks_2samp(ref.dropna(), cur.dropna()).pvalue)
        rows.append({"column": c, "psi": psi(ref, cur), "ks_pvalue": p_value})
    table = pd.DataFrame(rows).sort_values("psi", ascending=False)
    drifted = table[table["psi"] >= psi_alert]
    share = len(drifted) / len(columns)
    key_drifted = [
        c
        for c in key_features or []
        if table.loc[table["column"] == c, "psi"].iloc[0] >= psi_key_alert
    ]
    return {
        "n_columns": len(columns),
        "n_drifted": len(drifted),
        "share_drifted": round(share, 4),
        "dataset_drift": share > drift_share,
        "key_features_drifted": key_drifted,
        "top": [{"column": r.column, "psi": round(r.psi, 4)} for r in table.head(5).itertuples()],
    }
