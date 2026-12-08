from __future__ import annotations

import contextlib
import json
import tempfile
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from retrain_loop.model import ScoringModel


class Registry:
    def __init__(
        self, tracking_uri: str, experiment: str, model_name: str, artifact_root: Path
    ) -> None:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        if mlflow.get_experiment_by_name(experiment) is None:
            mlflow.create_experiment(experiment, artifact_location=artifact_root.as_uri())
        mlflow.set_experiment(experiment)
        self.client = MlflowClient()
        self.name = model_name

    def register(
        self,
        model: ScoringModel,
        features: list[str],
        run_name: str,
        params: dict[str, Any],
        metrics: dict[str, float],
        tags: dict[str, str],
    ) -> str:
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(params)
            mlflow.log_metrics({k: v for k, v in metrics.items() if v == v})
            mlflow.set_tags(tags)
            with tempfile.TemporaryDirectory() as tmp:
                model.save(Path(tmp), features)
                mlflow.log_artifacts(tmp, artifact_path="model")
        with contextlib.suppress(MlflowException):
            self.client.create_registered_model(self.name)
        mv = self.client.create_model_version(
            self.name, source=f"{run.info.artifact_uri}/model", run_id=run.info.run_id
        )
        self.client.set_model_version_tag(self.name, mv.version, "threshold", str(model.threshold))
        return str(mv.version)

    def set_alias(self, alias: str, version: str) -> None:
        self.client.set_registered_model_alias(self.name, alias, version)

    def version_of(self, alias: str) -> str | None:
        try:
            return str(self.client.get_model_version_by_alias(self.name, alias).version)
        except MlflowException:
            return None

    def load(self, alias: str) -> ScoringModel:
        local = mlflow.artifacts.download_artifacts(f"models:/{self.name}@{alias}")
        model = ScoringModel.load(Path(local))
        model.meta["registry_version"] = self.version_of(alias)
        return model

    def describe(self) -> list[dict[str, Any]]:
        aliases: dict[str, list[str]] = {}
        for alias, version in self.client.get_registered_model(self.name).aliases.items():
            aliases.setdefault(str(version), []).append(alias)
        versions = self.client.search_model_versions(f"name='{self.name}'")
        out = [
            {
                "version": str(mv.version),
                "aliases": aliases.get(str(mv.version), []),
                "kind": mv.tags.get("kind") or self.client.get_run(mv.run_id).data.tags.get("kind"),
                "run_id": mv.run_id,
            }
            for mv in versions
        ]
        return sorted(out, key=lambda d: int(d["version"]))


def dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
