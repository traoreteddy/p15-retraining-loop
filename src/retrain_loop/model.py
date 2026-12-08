from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

from retrain_loop.cost import best_threshold
from retrain_loop.features import TARGET


@dataclass
class ScoringModel:
    booster: xgb.Booster
    feature_order: list[str]
    threshold: float
    meta: dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        x = np.ascontiguousarray(df[self.feature_order].to_numpy(dtype=np.float32))
        return np.asarray(self.booster.inplace_predict(x, validate_features=False), dtype=float)

    def recalibrated(self, df: pd.DataFrame, cost: dict[str, float]) -> ScoringModel:
        threshold, _ = best_threshold(
            df[TARGET].to_numpy(), self.predict_proba(df), cost["fn"], cost["fp"]
        )
        return ScoringModel(self.booster, self.feature_order, threshold, dict(self.meta))

    def top_features(self, k: int) -> list[str]:
        gain = self.booster.get_score(importance_type="gain")
        names = self.booster.feature_names or [f"f{i}" for i in range(len(self.feature_order))]
        mapping = dict(zip(names, self.feature_order, strict=True))
        ranked = sorted(gain.items(), key=lambda kv: kv[1], reverse=True)
        return [mapping[n] for n, _ in ranked[:k]]

    def save(self, directory: Path, features: list[str]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(directory / "booster.ubj"))
        meta = {
            **self.meta,
            "threshold": self.threshold,
            "features": features,
            "n_features": len(features),
            "booster_feature_names": self.feature_order,
            "booster_feature_order": [features.index(f) for f in self.feature_order],
        }
        (directory / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, directory: Path) -> ScoringModel:
        meta = json.loads((directory / "model_meta.json").read_text())
        booster = xgb.Booster()
        booster.load_model(str(directory / "booster.ubj"))
        order = meta.get("booster_feature_names") or meta["features"]
        return cls(booster, list(order), float(meta["threshold"]), meta)


def train_challenger(
    data: pd.DataFrame, features: list[str], cfg: dict[str, Any], cost: dict[str, float], seed: int
) -> tuple[ScoringModel, dict[str, float]]:
    fit, val = train_test_split(
        data, test_size=cfg["validation_share"], stratify=data[TARGET], random_state=seed
    )
    y = fit[TARGET].to_numpy()
    weights = fit["_weight"].to_numpy() if "_weight" in fit else None
    hyper = {k: v for k, v in cfg.items() if k not in ("validation_share", "recent_weight")}
    clf = xgb.XGBClassifier(
        **hyper,
        objective="binary:logistic",
        eval_metric="auc",
        scale_pos_weight=float((y == 0).sum() / (y == 1).sum()),
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(fit[features].to_numpy(dtype=np.float32), y, sample_weight=weights)
    booster = clf.get_booster()
    model = ScoringModel(booster, list(features), 0.5)
    threshold, val_cost = best_threshold(
        val[TARGET].to_numpy(),
        model.predict_proba(val),
        cost["fn"],
        cost["fp"],
        val["_weight"].to_numpy() if "_weight" in val else None,
    )
    model.threshold = threshold
    return model, {"val_cost": val_cost, "threshold": threshold, "train_rows": len(fit)}
