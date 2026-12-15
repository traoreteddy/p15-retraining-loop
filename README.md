# Boucle de réentraînement automatique d'un modèle de scoring crédit

[![CI](https://github.com/traoreteddy/p15-retraining-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/traoreteddy/p15-retraining-loop/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-gestion%20des%20d%C3%A9pendances-DE5FE9)
![DVC](https://img.shields.io/badge/DVC-versionnage%20des%20donn%C3%A9es-13ADC7?logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-registre%20de%20mod%C3%A8les-0194E2?logo=mlflow&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-EB5E28)

Un modèle en production qui détecte sa propre dérive, se réentraîne, et **ne remplace le modèle en place que s'il est réellement meilleur**. Sinon, il demande une décision humaine.

> Projet personnel du parcours **AI Engineer** d'OpenClassrooms (P15).
> Il prolonge le modèle de scoring crédit de *Prêt à Dépenser*, entraîné au P6 puis déployé et surveillé au P8 ([pret-a-depenser-scoring-api](https://github.com/traoreteddy/pret-a-depenser-scoring-api)).

---

## Sommaire

- [Le problème](#le-problème)
- [La solution](#la-solution)
- [Résultats](#résultats)
- [Démarrage rapide](#démarrage-rapide)
- [Fonctionnement détaillé](#fonctionnement-détaillé)
- [Configuration](#configuration)
- [Structure du projet](#structure-du-projet)
- [Qualité et CI/CD](#qualité-et-cicd)
- [Limites et prochaines étapes](#limites-et-prochaines-étapes)

---

## Le problème

Le modèle de scoring du P8 est servi par une API et sa dérive est mesurée (PSI, Evidently). Mais **rien ne se passe ensuite** : la boucle MLOps est ouverte. Le modèle vieillit sans que personne ne soit alerté ni qu'une correction soit proposée.

L'enjeu est métier : un défaut de paiement non détecté coûte environ **dix fois** plus cher qu'un bon client refusé.

```
coût métier = (10 × faux négatifs + 1 × faux positifs) / nombre de dossiers
```

## La solution

Chaque mois, à l'arrivée d'un lot de dossiers labellisés :

```mermaid
flowchart LR
    A[Lot mensuel] --> B[Surveillance<br/>PSI + KS<br/>coût réel]
    B --> C{Déclencheur ?}
    C -- non --> Z[Mois suivant]
    C -- oui --> D[Candidats<br/>réentraîné<br/>seuil recalé]
    D --> E{Garde-fous}
    E -- un candidat valide --> F[Promotion<br/>alias champion<br/>export serving]
    E -- aucun + alerte coût --> G[Escalade<br/>revue humaine]
    E -- aucun --> Z
    D -. traçabilité .-> H[(MLflow<br/>registre)]
```

| Brique | Outil | Rôle |
|---|---|---|
| Versionnage des données | **DVC** | données brutes, modèle initial, lots mensuels ; pipeline `prepare → loop` |
| Registre de modèles | **MLflow** | une version par candidat, alias `champion` / `challenger` / `previous`, empreintes MD5 des données |
| Dérive des données | **PSI + Kolmogorov-Smirnov** | alerte globale et alerte sur les 10 variables les plus importantes du modèle |
| Dérive conceptuelle | **coût métier réel** | alerte si le coût dépasse la référence de plus de 10 % |
| Réentraînement | **XGBoost** | hyperparamètres du P6, données récentes pondérées ×5, seuil optimisé sur le coût |
| Orchestration | **GitHub Actions** | CI à chaque push, boucle mensuelle planifiée |

Le nouveau champion est exporté au **format de l'API du P8** (`booster.ubj` + `model_meta.json`) : elle le charge sans modification de code.

## Résultats

Six mois de production sont simulés à partir de dossiers **jamais vus à l'entraînement** :

| Mois | Événement simulé | Coût réel | Décision |
|---|---|---|---|
| 1-2 | production stable | 0,50 – 0,53 | pas de réentraînement |
| 3 | panne d'un fournisseur de score : 50 % de `EXT_SOURCE_3` manquants | 0,52 | réentraînement, candidats **refusés** (aucun gain) |
| 4 | + inflation de 15 %, + 25 % de clients de moins de 30 ans | 0,49 | réentraînement, candidats **refusés** |
| 5-6 | + dérive conceptuelle : 25 % de défauts chez les fortes mensualités | **0,83 – 0,85** | aucun candidat éligible, **escalade** |

![Coût métier réel par mois](reports/figures/cout_metier_par_mois.png)

![Champion et candidats à chaque réentraînement](reports/figures/candidats_vs_champion.png)

**À retenir**

- **8 candidats sur 8 refusés.** Aucun n'apportait de gain fiable : une boucle qui promeut chaque réentraînement aurait dégradé la production.
- **XGBoost absorbe la panne de données** grâce à sa gestion native des valeurs manquantes.
- **Face à la dérive conceptuelle**, le meilleur candidat (seuil recalé, mois 6) gagne 4 % sur les clients récents mais perd 7,4 % sur la population historique. C'est un arbitrage de politique de risque : la boucle le remonte à un humain au lieu de le trancher.
- La règle de dérive du P8 (« plus de 30 % des variables ») ne se serait **jamais déclenchée** ; l'alerte sur les variables clés a détecté la panne dès le mois 3.
- Le modèle de référence est reproduit : **AUC 0,777 et coût 0,504** sur le jeu figé (P8 : 0,778 et 0,501).

Le détail de chaque décision est dans [`reports/cycles/`](reports/cycles/).

## Démarrage rapide

Prérequis : [uv](https://docs.astral.sh/uv/) et le fichier `data_final.parquet` du P6 (non versionné dans Git).

```bash
git clone https://github.com/traoreteddy/p15-retraining-loop.git
cd p15-retraining-loop
uv sync

# données : depuis un remote DVC s'il est configuré…
uv run dvc pull
# …ou en copiant data_final.parquet dans data/raw/

uv run dvc repro               # prepare puis loop (≈ 30 s)
uv run retrain-loop status     # registre et état de la boucle
make mlflow-ui                 # http://127.0.0.1:5000
```

| Commande | Effet |
|---|---|
| `retrain-loop prepare` | découpe les données et génère les 6 lots mensuels |
| `retrain-loop run` | réinitialise puis exécute les 6 cycles |
| `retrain-loop cycle --month N` | exécute un seul cycle |
| `retrain-loop report` | régénère `history.csv`, `summary.json` et les graphiques |
| `retrain-loop status` | affiche les versions, leurs alias et l'état |
| `retrain-loop rollback` | restaure la version `previous` du champion |

## Fonctionnement détaillé

### Déclencheurs

Un seul suffit pour lancer un réentraînement :

| Déclencheur | Règle |
|---|---|
| Dérive globale | plus de 30 % des 38 variables avec un PSI ≥ 0,10 |
| Dérive d'une variable clé | une des 10 variables les plus importantes (gain XGBoost) avec un PSI ≥ 0,25 |
| Hausse du coût réel | coût > référence + 10 %, sur au moins 500 dossiers labellisés |
| Calendrier | 3 cycles sans réentraînement |

Le **PSI** (*Population Stability Index*) compare la répartition d'une variable entre les données d'entraînement et le mois courant, sur 10 déciles plus une classe pour les valeurs manquantes.

### Candidats

1. **Réentraîné** : nouveau XGBoost entraîné sur les données d'origine et les nouveaux mois (pondérés ×5), seuil optimisé sur le coût métier.
2. **Seuil recalé** : même modèle, seuil réoptimisé sur les labels récents qu'il n'a jamais vus.

### Garde-fous de promotion

Un candidat doit tous les respecter :

| Critère | Seuil |
|---|---|
| Gain de coût sur les 3 derniers mois (données non vues) | ≥ 1 % |
| Dégradation du coût sur le jeu figé | ≤ 2 % (5 % si l'alerte de coût est active) |
| Baisse d'AUC sur le jeu figé | ≤ 0,005 |
| Hausse de l'écart de taux de refus moins de 30 ans / autres | ≤ 5 points |

Chaque lot mensuel est coupé 70 / 30 : les candidats ne sont jamais évalués sur les données qui ont servi à les entraîner.

## Configuration

Tous les seuils sont dans [`params.yaml`](params.yaml) ; aucun n'est codé en dur. Exemple : passer `max_holdout_degradation_alert` de `0.05` à `0.08` suffit pour que le seuil recalé du mois 6 soit promu, ce qui montre que la décision relève d'un choix métier.

## Structure du projet

```
├── src/retrain_loop/
│   ├── data.py          # découpage et simulation des lots mensuels
│   ├── features.py      # variables dérivées (reprise du P6)
│   ├── drift.py         # PSI, Kolmogorov-Smirnov, variables clés
│   ├── triggers.py      # déclencheurs de réentraînement
│   ├── model.py         # entraînement, recalage du seuil, export
│   ├── promotion.py     # garde-fous
│   ├── registry.py      # registre MLflow et alias
│   ├── cycle.py         # orchestration d'un cycle, escalade, rollback
│   ├── report.py        # historique et graphiques
│   └── cli.py           # commandes retrain-loop
├── tests/               # 20 tests unitaires et d'intégration
├── reports/             # décisions par cycle, historique, graphiques
├── models/champion_v1.dvc
├── data/raw/data_final.parquet.dvc
├── params.yaml          # seuils et hyperparamètres
├── dvc.yaml             # pipeline prepare → loop
└── .github/workflows/   # ci.yml, retrain.yml
```

## Qualité et CI/CD

```bash
make lint      # ruff
make test      # pytest + couverture
```

- **20 tests** : coût métier, PSI, déclencheurs, garde-fous, simulation, et un test d'intégration qui rejoue un cycle complet sur données synthétiques (réentraînement, promotion, export, retour arrière).
- **`ci.yml`** : lint et tests à chaque push et pull request.
- **`retrain.yml`** : chaque mois, `dvc pull`, `dvc repro`, avertissement en cas d'escalade, archivage des rapports et du modèle.

## Limites et prochaines étapes

- Les lots mensuels sont **simulés** : les données Home Credit n'ont pas de vraie dimension temporelle.
- Brancher la boucle sur les prédictions et labels réels du PostgreSQL du P8.
- Configurer un remote DVC (S3) et un serveur MLflow partagé ; sans remote, le workflow mensuel ne peut pas récupérer les données.
- Déployer le challenger en mode *shadow* avant toute promotion.
- Ajouter un intervalle de confiance (bootstrap) aux comparaisons de coût.

---

**Teddy Moustapha Traoré** · AI Engineer · [GitHub](https://github.com/traoreteddy) · [teddfullstack.dev](https://teddfullstack.dev)
