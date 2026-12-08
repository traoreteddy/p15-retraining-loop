from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Decision:
    retrain: bool
    reasons: list[str] = field(default_factory=list)
    performance_alert: bool = False


def decide(
    drift: dict[str, Any],
    realized_cost: float | None,
    n_labels: int,
    reference_cost: float,
    cycles_since_retrain: int,
    cfg: dict[str, Any],
) -> Decision:
    reasons = []
    if drift["dataset_drift"]:
        reasons.append(
            f"dérive des données : {drift['n_drifted']}/{drift['n_columns']} variables "
            f"au-dessus du PSI d'alerte"
        )
    if drift.get("key_features_drifted"):
        reasons.append("dérive de variables clés : " + ", ".join(drift["key_features_drifted"]))
    limit = reference_cost * (1 + cfg["cost_tolerance"])
    performance_alert = (
        realized_cost is not None and n_labels >= cfg["min_labels"] and realized_cost > limit
    )
    if performance_alert:
        reasons.append(f"coût métier réalisé {realized_cost:.3f} > seuil {limit:.3f}")
    if cycles_since_retrain >= cfg["max_cycles_without_retrain"]:
        reasons.append(f"calendrier : {cycles_since_retrain} cycles sans réentraînement")
    return Decision(bool(reasons), reasons, performance_alert)
