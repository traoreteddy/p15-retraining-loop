from __future__ import annotations

from typing import Any


def promotion_decision(
    champion: dict[str, dict[str, float]],
    challenger: dict[str, dict[str, float]],
    cfg: dict[str, Any],
    performance_alert: bool = False,
) -> tuple[bool, list[str]]:
    checks = []
    tolerance = cfg[
        "max_holdout_degradation_alert" if performance_alert else "max_holdout_degradation"
    ]
    ch_recent, cl_recent = champion["recent"]["cost"], challenger["recent"]["cost"]
    gain = (ch_recent - cl_recent) / ch_recent
    checks.append(
        (gain >= cfg["min_recent_gain"], f"gain de coût sur la période récente {gain:+.1%}")
    )
    ch_hold, cl_hold = champion["holdout"]["cost"], challenger["holdout"]["cost"]
    degradation = (cl_hold - ch_hold) / ch_hold
    checks.append(
        (
            degradation <= tolerance,
            f"évolution du coût sur le jeu figé {degradation:+.1%} (tolérance {tolerance:.0%})",
        )
    )
    auc_drop = champion["holdout"]["auc"] - challenger["holdout"]["auc"]
    checks.append(
        (auc_drop <= cfg["max_auc_drop"], f"variation d'AUC sur le jeu figé {-auc_drop:+.4f}")
    )
    gap_ch = abs(champion["holdout"].get("fairness_gap", 0.0))
    gap_cl = abs(challenger["holdout"].get("fairness_gap", 0.0))
    checks.append(
        (
            gap_cl - gap_ch <= cfg["max_fairness_gap_increase"],
            f"écart de refus jeunes / autres {gap_ch:.3f} -> {gap_cl:.3f}",
        )
    )
    ok = all(c for c, _ in checks)
    return ok, [("OK  " if c else "KO  ") + msg for c, msg in checks]
