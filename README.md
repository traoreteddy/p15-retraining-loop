# P14 — Boucle de réentraînement automatique du scoring crédit

[![CI](https://github.com/traoreteddy/p14-retraining-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/traoreteddy/p14-retraining-loop/actions/workflows/ci.yml)

Projet personnel technique du parcours AI Engineer (OpenClassrooms). Il prolonge le
modèle de scoring de **Prêt à Dépenser** construit au P6 et déployé au P8 : le P8 détectait
la dérive mais ne faisait rien ensuite (`retrain_stub.py`). Ce projet ferme la boucle.

```
lot mensuel ─► dérive (PSI/KS) ─► déclencheurs ─► candidats ─► garde-fous ─► promotion
               coût réalisé        dérive clé       réentraîné    coût récent      alias champion
                                   coût > +10 %     seuil recalé  jeu figé         export serving
                                   calendrier                     AUC, équité      ou escalade
```

## Ce que fait la boucle

| Brique | Outil | Détail |
|---|---|---|
| Versionnage des données | DVC | données brutes, modèle initial, lots de production, pipeline `dvc.yaml` |
| Suivi et registre | MLflow (SQLite) | une version par candidat, alias `champion` / `challenger` / `previous`, empreintes MD5 des données en tags |
| Dérive des données | PSI + Kolmogorov-Smirnov | alerte globale (> 30 % des variables) **et** alerte sur les 10 variables les plus importantes du modèle |
| Dérive conceptuelle | coût métier réalisé | labels du mois, alerte si coût > référence + 10 % |
| Réentraînement | XGBoost | hyperparamètres du P6, données récentes pondérées ×5, seuil optimisé sur le coût |
| Candidat léger | recalage du seuil | même modèle, seuil réoptimisé sur les labels récents jamais vus |
| Garde-fous | règles explicites | gain ≥ 1 % sur la période récente, jeu figé dégradé ≤ 2 % (5 % si alerte de performance), AUC −0,005 max, écart de refus jeunes/autres +5 pts max |
| Escalade | rapport de cycle | alerte de performance sans candidat éligible ⇒ revue humaine |
| Retour arrière | `retrain-loop rollback` | restaure la version `previous` |
| Orchestration | GitHub Actions | CI (lint, tests) et workflow mensuel `dvc repro` |

Le modèle exporté dans `models/serving/` garde le format du P8 (`booster.ubj` +
`model_meta.json` avec `booster_feature_order`) : l'API du P8 peut le charger sans modification.

## Démarrage

```bash
uv sync
uv run dvc pull            # si un remote DVC est configuré ; sinon data/raw doit contenir data_final.parquet
uv run dvc repro           # prepare puis loop
uv run retrain-loop status
make mlflow-ui             # http://127.0.0.1:5000
```

Commandes : `prepare`, `bootstrap`, `cycle --month N`, `run`, `report`, `status`, `rollback`.
Tous les seuils sont dans `params.yaml`.

## Scénario simulé

Les lots mensuels (3 500 dossiers) viennent de la partie test du P6, jamais vue à l'entraînement.

| Mois | Événement simulé |
|---|---|
| 1-2 | production stable |
| 3 | panne du fournisseur de score externe : 50 % de `EXT_SOURCE_3` manquants |
| 4 | + inflation de 15 % des montants, + 25 % de clients de moins de 30 ans |
| 5-6 | + dérive conceptuelle : les emprunteurs aux mensualités les plus élevées (quartile haut) font défaut à 25 % |

## Résultats

| Mois | Dérive | Coût réalisé | Décision |
|---|---|---|---|
| 1-2 | aucune | 0,50 – 0,53 | pas de réentraînement |
| 3-4 | variables clés (`EXT_SOURCE_*`) | 0,49 – 0,52 | réentraînement, **aucun candidat promu** (pas de gain) |
| 5-6 | variables clés + coût | **0,83 – 0,85** | réentraînement, aucun candidat éligible, **escalade** |

- Le garde-fou a bloqué 8 candidats sur 8 : aucun n'apportait un gain fiable sur la période récente.
  Promouvoir automatiquement chaque modèle réentraîné aurait légèrement dégradé le jeu figé.
- XGBoost absorbe bien la panne d'`EXT_SOURCE_3` (valeurs manquantes gérées nativement).
- Face à la dérive conceptuelle, le meilleur candidat (seuil recalé, mois 6) gagne 4 % sur la
  période récente mais dégrade de 7,4 % la population historique : c'est un arbitrage métier,
  remonté par l'escalade au lieu d'être tranché par la machine.

Les détails de chaque cycle sont dans `reports/cycles/`.

![Coût réalisé](reports/figures/cout_metier_par_mois.png)
![Candidats](reports/figures/candidats_vs_champion.png)

## Tests

```bash
make lint && make test
```

Le test d'intégration rejoue un cycle complet sur des données synthétiques : détection,
réentraînement, promotion, export, puis retour arrière.

## Structure

```
src/retrain_loop/   config, features, data (simulation), drift, triggers, model,
                    promotion, registry (MLflow), cycle (orchestration), report, cli
tests/              tests unitaires et d'intégration
params.yaml         seuils et hyperparamètres
dvc.yaml            pipeline prepare → loop
.github/workflows/  ci.yml, retrain.yml
```
