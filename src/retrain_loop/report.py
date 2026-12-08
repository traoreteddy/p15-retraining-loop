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

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(
        hist["month"],
        hist["recent_cost_static_v1"],
        "o-",
        color="#9a9a9a",
        label="Modèle figé v1 (sans boucle)",
    )
    ax.plot(
        hist["month"],
        hist["recent_cost_loop_champion"],
        "o-",
        color="#1f5fbf",
        label="Champion de la boucle",
    )
    for r in hist[hist["promoted"]].itertuples():
        ax.annotate(
            f"v{r.champion_version}",
            (r.month, r.recent_cost_loop_champion),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
        )
    ax.set_xlabel("Mois de production simulé")
    ax.set_ylabel("Coût métier moyen par dossier")
    ax.set_title("Coût métier sur la période récente : modèle figé vs boucle de réentraînement")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figs / "cout_metier_par_mois.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = ["#c0392b" if r else "#2e8b57" for r in hist["retrain"]]
    ax.bar(hist["month"], hist["share_drifted"] * 100, color=colors)
    ax.axhline(30, ls="--", color="#555", lw=1)
    ax.text(hist["month"].min() - 0.4, 31, "seuil de dérive (30 %)", fontsize=8, color="#555")
    ax.set_xlabel("Mois de production simulé")
    ax.set_ylabel("% de variables en dérive")
    ax.set_title("Dérive des données par mois (rouge : réentraînement déclenché)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figs / "derive_par_mois.png", dpi=150)
    plt.close(fig)
    return hist
