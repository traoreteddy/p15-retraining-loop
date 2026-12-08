from __future__ import annotations

import json
import shutil
from typing import Any

import pandas as pd

from retrain_loop.config import Paths
from retrain_loop.cost import evaluate
from retrain_loop.data import file_md5, load_batch, split_batch
from retrain_loop.drift import drift_report
from retrain_loop.features import TARGET, load_features
from retrain_loop.model import ScoringModel, train_challenger
from retrain_loop.promotion import promotion_decision
from retrain_loop.registry import Registry, dump
from retrain_loop.triggers import decide


class Loop:
    def __init__(self, p: Paths, params: dict[str, Any]) -> None:
        self.p, self.params = p, params
        self.features = load_features(p.champion_v1 / "model_meta.json")
        reg = params["registry"]
        self.registry = Registry(
            p.tracking_uri, reg["experiment"], reg["model_name"], p.root / "mlartifacts"
        )
        self.cost = params["cost"]
        self.seed = params["seed"]

    def _metrics(self, model: ScoringModel, df: pd.DataFrame) -> dict[str, float]:
        return evaluate(
            df[TARGET].to_numpy(),
            model.predict_proba(df),
            model.threshold,
            self.cost["fn"],
            self.cost["fp"],
            df["AGE_ANNEES"].to_numpy(),
            self.params["promotion"]["young_age_max"],
        )

    def _batch_parts(self, month: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        return split_batch(
            load_batch(self.p, month), self.params["split"]["batch_eval_share"], self.seed + month
        )

    def _training_data(self, months: list[int]) -> pd.DataFrame:
        base = pd.read_parquet(self.p.processed / "train.parquet").assign(_weight=1.0)
        recent = [
            self._batch_parts(m)[0].assign(_weight=float(self.params["model"]["recent_weight"]))
            for m in months
        ]
        return pd.concat([base, *recent], ignore_index=True)

    def load_state(self) -> dict[str, Any]:
        return json.loads(self.p.state.read_text())

    def bootstrap(self) -> dict[str, Any]:
        champion = ScoringModel.load(self.p.champion_v1)
        holdout = pd.read_parquet(self.p.processed / "holdout.parquet")
        metrics = self._metrics(champion, holdout)
        version = self.registry.register(
            champion,
            self.features,
            run_name="champion_v1_P8",
            params={"origin": "P6/P8", "threshold": champion.threshold},
            metrics={f"holdout_{k}": v for k, v in metrics.items()},
            tags={
                "stage": "bootstrap",
                "kind": "initial_p8",
                "source_run_id": str(champion.meta.get("run_id")),
            },
        )
        self.registry.set_alias("champion", version)
        champion.save(self.p.serving, self.features)
        state = {
            "reference_cost": metrics["cost"],
            "reference_months": [],
            "cycles_since_retrain": 0,
            "champion_version": version,
            "holdout_champion_v1": metrics,
            "history": [],
        }
        dump(state, self.p.state)
        return state

    def run_cycle(self, month: int) -> dict[str, Any]:
        state = self.load_state()
        trig, prom = self.params["triggers"], self.params["promotion"]
        batch = load_batch(self.p, month)
        window = range(max(1, month - self.params["split"]["recent_window"] + 1), month + 1)
        recent = pd.concat([self._batch_parts(m)[1] for m in window], ignore_index=True)
        holdout = pd.read_parquet(self.p.processed / "holdout.parquet")
        champion = self.registry.load("champion")
        static = ScoringModel.load(self.p.champion_v1)

        reference = self._training_data(state["reference_months"])
        reference = reference.sample(n=min(20000, len(reference)), random_state=self.seed)
        drift = drift_report(
            reference,
            batch,
            self.features,
            trig["psi_alert"],
            trig["drift_share"],
            champion.top_features(trig["key_features"]),
            trig["psi_key_alert"],
        )
        realized = self._metrics(champion, batch)
        decision = decide(
            drift,
            realized["cost"],
            len(batch),
            state["reference_cost"],
            state["cycles_since_retrain"],
            trig,
        )
        result: dict[str, Any] = {
            "month": month,
            "champion_version_before": champion.meta["registry_version"],
            "drift": drift,
            "realized_champion": realized,
            "reference_cost": state["reference_cost"],
            "decision": {"retrain": decision.retrain, "reasons": decision.reasons},
        }

        promoted = False
        if decision.retrain:
            months = list(range(1, month + 1))
            train_data = self._training_data(months)
            retrained, info = train_challenger(
                train_data, self.features, self.params["model"], self.cost, self.seed
            )
            retrained.meta.update({"kind": "retrained", "trained_on_months": months})
            candidates = {"retrained": retrained}
            unseen = [m for m in window if m > max(state["reference_months"], default=0)]
            calib = (
                pd.concat([self._batch_parts(m)[0] for m in unseen], ignore_index=True)
                if unseen
                else pd.DataFrame()
            )
            if len(calib) >= trig["min_labels"]:
                recal = champion.recalibrated(calib, self.cost)
                recal.meta.update(
                    {
                        "kind": "recalibrated",
                        "trained_on_months": state["reference_months"],
                        "calibrated_on_months": unseen,
                    }
                )
                candidates["recalibrated"] = recal
            champion_scores = {
                "holdout": self._metrics(champion, holdout),
                "recent": self._metrics(champion, recent),
            }
            evaluated = {}
            for kind, model in candidates.items():
                scores = {
                    "holdout": self._metrics(model, holdout),
                    "recent": self._metrics(model, recent),
                }
                ok, checks = promotion_decision(
                    champion_scores, scores, prom, decision.performance_alert
                )
                version = self.registry.register(
                    model,
                    self.features,
                    run_name=f"{kind}_month_{month:02d}",
                    params={**self.params["model"], "kind": kind, "threshold": model.threshold},
                    metrics={
                        **{f"holdout_{k}": v for k, v in scores["holdout"].items()},
                        **{f"recent_{k}": v for k, v in scores["recent"].items()},
                    },
                    tags={
                        "stage": "candidate",
                        "kind": kind,
                        "month": str(month),
                        "triggers": " | ".join(decision.reasons),
                        "eligible": str(ok),
                        "data_md5_train": file_md5(self.p.processed / "train.parquet"),
                        **{
                            f"data_md5_batch_{m:02d}": file_md5(
                                self.p.production / f"batch_{m:02d}.parquet"
                            )
                            for m in months
                        },
                    },
                )
                evaluated[kind] = {
                    "version": version,
                    "threshold": model.threshold,
                    "scores": scores,
                    "checks": checks,
                    "eligible": ok,
                    "model": model,
                }
            eligible = [k for k, v in evaluated.items() if v["eligible"]]
            best = (
                min(eligible, key=lambda k: evaluated[k]["scores"]["recent"]["cost"])
                if eligible
                else min(evaluated, key=lambda k: evaluated[k]["scores"]["recent"]["cost"])
            )
            self.registry.set_alias("challenger", evaluated[best]["version"])
            promoted = bool(eligible)
            if promoted:
                chosen = evaluated[best]
                self.registry.set_alias("previous", state["champion_version"])
                self.registry.set_alias("champion", chosen["version"])
                chosen["model"].save(self.p.serving, self.features)
                state["reference_cost"] = chosen["scores"]["holdout"]["cost"]
                if best == "retrained":
                    state["reference_months"] = months
                state["champion_version"] = chosen["version"]
                champion = chosen["model"]
            state["cycles_since_retrain"] = 0
            result["retraining"] = {
                "train_rows": len(train_data),
                "val_cost": info["val_cost"],
                "champion_scores": champion_scores,
                "candidates": {
                    k: {kk: vv for kk, vv in v.items() if kk != "model"}
                    for k, v in evaluated.items()
                },
                "selected": best if promoted else None,
                "promoted": promoted,
            }
            if decision.performance_alert and not promoted:
                result["escalation"] = (
                    "coût réalisé au-dessus du seuil et aucun candidat éligible : "
                    "revue humaine requise"
                )
        else:
            state["cycles_since_retrain"] += 1

        result["champion_version_after"] = state["champion_version"]
        result["recent_cost"] = {
            "static_v1": self._metrics(static, recent)["cost"],
            "loop_champion": self._metrics(champion, recent)["cost"],
        }
        state["history"] = [h for h in state["history"] if h["month"] != month] + [
            {
                "month": month,
                "retrain": decision.retrain,
                "promoted": promoted,
                "champion_version": state["champion_version"],
                "share_drifted": drift["share_drifted"],
                "realized_cost": realized["cost"],
                **{f"recent_cost_{k}": v for k, v in result["recent_cost"].items()},
            }
        ]
        dump(state, self.p.state)
        dump(result, self.p.reports / "cycles" / f"cycle_{month:02d}.json")
        return result

    def rollback(self) -> str:
        previous = self.registry.version_of("previous")
        if previous is None:
            raise RuntimeError("aucune version précédente à restaurer")
        self.registry.set_alias("champion", previous)
        model = self.registry.load("champion")
        model.save(self.p.serving, self.features)
        state = self.load_state()
        state["champion_version"] = previous
        dump(state, self.p.state)
        return previous


def reset(p: Paths) -> None:
    for path in [p.root / "mlflow.db", p.state]:
        path.unlink(missing_ok=True)
    for d in [p.root / "mlartifacts", p.reports / "cycles", p.serving]:
        shutil.rmtree(d, ignore_errors=True)
