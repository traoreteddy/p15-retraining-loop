from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("RETRAIN_ROOT", Path(__file__).resolve().parents[2]))


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw" / "data_final.parquet"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def production(self) -> Path:
        return self.root / "data" / "production"

    @property
    def champion_v1(self) -> Path:
        return self.root / "models" / "champion_v1"

    @property
    def serving(self) -> Path:
        return self.root / "models" / "serving"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def state(self) -> Path:
        return self.root / "reports" / "state.json"

    @property
    def tracking_uri(self) -> str:
        return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{self.root / 'mlflow.db'}")


def load_params(root: Path = ROOT) -> dict[str, Any]:
    with open(root / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def paths(root: Path = ROOT) -> Paths:
    return Paths(root)
