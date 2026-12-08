from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from retrain_loop.config import Paths  # noqa: E402


def build(p: Paths) -> pd.DataFrame:
    state = json.loads(p.state.read_text())
    hist = pd.DataFrame(state["history"]).sort_values("month")
    hist.to_csv(p.reports / "history.csv", index=False)
    summary = {
        "cycles": int(len(hist)),
        "retrainings": int(hist["retrain"].sum()),
        "promotions": int(hist["promoted"].sum()),
        "final_champion_version": str(state["champion_version"]),
        "mean_recent_cost_static_v1": round(float(hist["recent_cost_static_v1"].mean()), 4),
        "mean_recent_cost_loop": round(float(hist["recent_cost_loop_champion"].mean()), 4),
        "max_realized_cost": round(float(hist["realized_cost"].max()), 4),
        "reference_cost": round(float(state["holdout_champion_v1"]["cost"]), 4),
    }
    (p.reports / "summary.json").write_text(json.dumps(summary, indent=2))
    figs = p.reports / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    limit = state["holdout_champion_v1"]["cost"] * 1.10
    cycles = [
        json.loads((p.reports / "cycles" / f"cycle_{m:02d}.json").read_text())
        for m in hist["month"]
    ]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(
        hist["month"],
        hist["realized_cost"],
        "o-",
        color="#1f5fbf",
        label="Coût réalisé du champion",
    )
    ax.axhline(
        limit,
        ls="--",
        color="#c0392b",
        lw=1.2,
        label=f"Seuil d'alerte (référence + 10 % = {limit:.3f})",
    )
    for c in cycles:
        if "escalation" in c:
            ax.annotate(
                "escalade",
                (c["month"], c["realized_champion"]["cost"]),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=9,
                color="#c0392b",
            )
    ax.set_ylim(0.4, max(0.95, hist["realized_cost"].max() + 0.08))
    ax.set_xlabel("Mois de production simulé")
    ax.set_ylabel("Coût métier moyen par dossier")
    ax.set_title("Coût métier réalisé par mois (labels du mois)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(figs / "cout_metier_par_mois.png", dpi=150)
    plt.close(fig)

    rows = [c for c in cycles if "retraining" in c]
    if rows:
        labels = [f"M{c['month']}" for c in rows]
        series = {
            "Champion": [c["retraining"]["champion_scores"]["recent"]["cost"] for c in rows],
            "Réentraîné": [
                c["retraining"]["candidates"]["retrained"]["scores"]["recent"]["cost"] for c in rows
            ],
            "Seuil recalé": [
                c["retraining"]["candidates"]
                .get("recalibrated", {})
                .get("scores", {})
                .get("recent", {})
                .get("cost", float("nan"))
                for c in rows
            ],
        }
        colors = {"Champion": "#1f5fbf", "Réentraîné": "#e67e22", "Seuil recalé": "#8e44ad"}
        fig, ax = plt.subplots(figsize=(8, 4.2))
        width = 0.26
        for i, (name, values) in enumerate(series.items()):
            xs = [j + (i - 1) * width for j in range(len(rows))]
            ax.bar(xs, values, width, label=name, color=colors[name])
        ax.set_xticks(range(len(rows)), labels)
        ax.set_ylim(0.4, None)
        ax.set_ylabel("Coût métier (3 derniers mois, données non vues)")
        ax.set_title("Champion vs candidats à chaque réentraînement")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=False, ncol=3, loc="upper left")
        fig.tight_layout()
        fig.savefig(figs / "candidats_vs_champion.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = ["#c0392b" if r else "#2e8b57" for r in hist["retrain"]]
    ax.bar(hist["month"], hist["share_drifted"] * 100, color=colors)
    ax.axhline(30, ls="--", color="#555", lw=1)
    ax.text(0.6, 31.5, "seuil de dérive globale (30 %)", fontsize=8, color="#555")
    ax.set_ylim(0, 40)
    ax.set_xlabel("Mois de production simulé")
    ax.set_ylabel("% de variables en dérive")
    ax.set_title("Dérive des données par mois (rouge : réentraînement déclenché)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figs / "derive_par_mois.png", dpi=150)
    plt.close(fig)
    return hist
