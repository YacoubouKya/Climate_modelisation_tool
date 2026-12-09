# Climate_modelisation_tool

Étude du risque inondation de bout en bout, de la donnée météo à la prime : fusion de
sources, modèle de fréquence d'événement, tarification par segment avec crédibilité,
cartographie et rapport. Application Streamlit issue d'un hackathon, accompagnée d'une
démonstration reproductible et de tests sur les calculs de tarification.

Application en ligne : https://climateriskanalytics.streamlit.app/

## Contexte métier

En assurance habitation, l'inondation est un risque rare, très concentré
géographiquement et fortement lié aux épisodes de pluie. Tarifer ce risque demande
d'estimer, pour chaque segment du portefeuille (une commune par exemple), une fréquence
de sinistre et un coût moyen, puis de ramener la charge attendue à l'année et au bien
assuré. Les données utiles sont dispersées : relevés météo, géographie des sites,
portefeuille assuré, historique des sinistres.

## Objectif

Construire un outil qui enchaîne ces étapes sans écrire de code, et montrer sur un jeu de
données simulé que la chaîne produit une prime cohérente avec la sinistralité observée :

1. fusionner les sources et construire des variables climatiques (pluie cumulée) ;
2. modéliser la probabilité d'inondation d'un site un jour donné ;
3. en déduire une prime pure puis commerciale par segment et par bien assuré ;
4. contrôler la prime par le ratio observé / attendu.

## Méthode

### Données

Le jeu de `docs/donnees_exemple/` est **simulé** (script `generer_donnees.py`, graine
fixe). Les huit communes sont réelles ; les 40 quartiers, les relevés météo 2022-2024, le
portefeuille et les sinistres sont inventés.

| Fichier | Contenu |
|---|---|
| `climat.csv` | Météo journalière par commune : pluie, température, humidité |
| `geographie.csv` | Cinq quartiers (sites) par commune : coordonnées, altitude, distance au cours d'eau, zone inondable, type urbain ou rural |
| `exposition.csv` | Portefeuille par site : nombre de biens, valeur assurée moyenne (euros) |
| `evenements.csv` | Inondation (0/1) et coût des sinistres, par site et par jour |

Dans le générateur, la probabilité d'inondation dépend de la pluie cumulée sur 3 jours,
de l'altitude, de la distance au cours d'eau, de la zone inondable et du caractère
urbain ; le coût dépend du nombre de biens et de leur valeur.

### Prétraitement

Fusion des sources sur leurs colonnes communes (commune, site, date). Les cumuls et
moyennes glissantes sont calculés séparément pour chaque identifiant choisi (site ou
commune), pour ne pas mélanger deux séries. La démonstration calcule la pluie cumulée
sur 3 et 7 jours site par site.
L'application propose aussi une agrégation journalière ou mensuelle selon le type de
variable (somme pour les cumuls et les coûts, maximum pour les indicateurs 0/1, moyenne
sinon).

### Modèle de fréquence

Classification de l'événement (inondation d'un site un jour donné), avec un découpage
temporel : apprentissage sur les dates anciennes, test sur les plus récentes. Les
variables qui révèlent la cible (le coût du sinistre par exemple) sont exclues
automatiquement. Comme l'événement est rare, la métrique principale est l'AUC ROC,
complétée par l'AUC PR.

### Tarification (`climatool/pricing.py`)

Pour un segment s, sur une période de T années :

```
Charge attendue annuelle   C(s) = somme sur les observations de s de (p x coût moyen(s)) / T
Prime pure par bien        P(s) = C(s) / E(s)
Prime commerciale          P(s) x (1 + sécurité) / (1 - frais - marge)
Ratio observé / attendu    charge observée annuelle / C(s)
```

- p : probabilité d'événement prédite par le modèle. Elle peut être recalée pour que sa
  moyenne égale la fréquence observée, ce qui est nécessaire si le modèle a été entraîné
  avec une pondération des classes.
- Coût moyen avec crédibilité de type Bühlmann : `Z = n / (n + k)`, où n est le nombre de
  sinistres du segment, et `coût(s) = Z x coût observé(s) + (1 - Z) x coût global`. Un
  segment sans sinistre reçoit le coût global.
- Exposition E(s) : somme des biens des sites du segment, moyennée sur les dates.
- T : (dernière date - première date + 1 jour) / 365,25.

## Résultats

Produits par `python scripts/demo_tarification.py`, reproduits à l'identique par les
tests (`tests/test_demo.py`). Le détail est dans [`resultats/`](resultats/).

Protocole : modèles appris sur 2022-2023 (29 200 observations jour x site, 302
inondations), évalués et tarifés sur 2024 (14 640 observations, 251 inondations).
Variables : pluie du jour, cumulée sur 3 et 7 jours, température, humidité, altitude,
distance au cours d'eau, zone inondable, type de zone.

| Modèle | AUC ROC (test 2024) | AUC PR (test 2024) |
|---|---|---|
| Régression logistique | 0,945 | 0,695 |
| Forêt aléatoire | 0,936 | 0,645 |

Tarification 2024 par commune avec la régression logistique, sans recalage (fréquence
moyenne prédite 1,74 % pour 1,71 % observée), crédibilité k = 10, chargements de sécurité
10 %, frais 15 % et marge 5 % (facteur 1,375) :

| Commune | Inondations | Crédibilité Z | Observé / attendu | Prime pure par bien | Prime commerciale par bien |
|---|---|---|---|---|---|
| Nimes | 103 | 0,91 | 0,96 | 2 382,69 EUR | 3 276,20 EUR |
| Nantes | 21 | 0,68 | 0,96 | 848,68 EUR | 1 166,94 EUR |
| Lyon | 18 | 0,64 | 1,02 | 516,89 EUR | 710,73 EUR |
| Montpellier | 28 | 0,74 | 1,13 | 771,01 EUR | 1 060,14 EUR |
| Paris | 9 | 0,47 | 0,95 | 240,65 EUR | 330,89 EUR |
| Sommieres | 42 | 0,81 | 0,99 | 2 388,06 EUR | 3 283,58 EUR |
| Quimperle | 26 | 0,72 | 0,90 | 887,36 EUR | 1 220,13 EUR |
| Strasbourg | 4 | 0,29 | 0,49 | 195,42 EUR | 268,70 EUR |

Sur le portefeuille, la charge attendue est de 14 849 661 EUR pour 14 472 037 EUR
observés (ratio 0,97). Lecture :

- la régression logistique fait mieux que la forêt aléatoire, ce qui est cohérent avec
  un générateur de forme logistique ;
- la fréquence de 2024, plus élevée que celle de 2022-2023, est bien anticipée par le
  modèle, car elle s'explique par la pluie observée ;
- Strasbourg n'a connu que 4 inondations en 2024, pour environ 8 attendues par le modèle
  (fréquence modélisée 0,42 % contre 0,22 % observée, voir `resultats/`), d'où un ratio
  de 0,49. Sur un si petit nombre de sinistres, l'écart relève surtout du hasard : un
  ratio par segment se lit toujours avec son nombre de sinistres.

## Limites

- **Données simulées.** Les chiffres illustrent la méthode ; ils ne décrivent aucun
  portefeuille réel. Le modèle retrouve une structure que le générateur a lui-même posée.
- **Primes irréalistes.** La prime pure moyenne obtenue, 702,84 EUR par bien et par an,
  est très au-dessus d'une prime inondation réaliste : les coûts simulés sont à recalibrer.
- **Contrôle partiel.** La fréquence de 2024 est prédite hors échantillon, mais le coût
  moyen est estimé sur les sinistres de 2024 eux-mêmes : le ratio observé / attendu
  contrôle la fréquence, ce n'est pas un contrôle a posteriori complet.
- **Pas de modèle fréquence-sévérité classique.** La sévérité est un coût moyen par
  segment avec crédibilité, sans GLM Gamma ; la fréquence n'est pas un GLM Poisson.
- **Pas de tendance climatique.** Le modèle suppose que la relation pluie-inondation est
  stable dans le temps ; aucun scénario climatique n'est projeté.
- **Cartographie.** Le rendu des fonds de carte n'a pas été vérifié visuellement.

## Installation et lancement

Python 3.11 à 3.13 (tests exécutés sous 3.11 et 3.13). Versions des dépendances fixées
dans `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt

streamlit run clim_app.py              # application
python scripts/demo_tarification.py    # démonstration, réécrit resultats/
pytest                                 # tests
```

Dans l'application, chargez les quatre fichiers de `docs/donnees_exemple/` en leur
attribuant leur type (Climat, Géographie, Exposition, Événements), fusionnez, puis suivez
les pages dans l'ordre.

## Démo en ligne

https://climateriskanalytics.streamlit.app/

| Comparaison des modèles | Évaluation par zone |
|---|---|
| ![Modélisation](docs/screenshots/02_modelisation.png) | ![Évaluation](docs/screenshots/03_evaluation.png) |
| **Tarification** | **Chargement** |
| ![Tarification](docs/screenshots/04_tarification.png) | ![Chargement](docs/screenshots/01_chargement.png) |

Pages de l'application :

| Page | Contenu |
|---|---|
| Cadrage | Objectif, unité d'analyse, cible, contexte ; repris dans le rapport |
| Chargement | Fichiers CSV ou Excel étiquetés par type, fusion automatique |
| EDA climatique | Aperçu des données et série temporelle d'une variable |
| Prétraitement | Dates, agrégation, cumuls et moyennes glissantes par zone, valeurs extrêmes |
| Modélisation | Modèle unique ou comparaison (Random Forest, Gradient Boosting, régression logistique ou linéaire, Ridge, Lasso, arbre, Extra Trees, AdaBoost, KNN, Naive Bayes), affinage des hyperparamètres conservé seulement s'il améliore le score de test, découpage temporel, gestion du déséquilibre, exclusion des fuites de données |
| Évaluation | Matrice de confusion, courbes ROC et précision-rappel, résidus en régression ; par zone : taux observé et prédit, rappel, AUC ROC |
| Tarification | Prime pure et commerciale par segment, crédibilité, recalage, ratio observé / attendu, export CSV |
| Cartographie | Fréquence prédite et observée, prime par segment ; heatmap, points, marqueurs (Folium) ou colonnes 3D (PyDeck) |
| Reporting | Rapport HTML personnalisable, généré en mémoire et téléchargeable |

## Structure du dépôt

```
clim_app.py                   Application Streamlit : navigation et pages
climatool/
    data_loader.py            Lecture CSV / Excel
    data_utils.py             Fusion des sources
    preprocessing.py          Agrégation, cumuls et moyennes glissantes par zone
    model_utils.py            Type de tâche, préprocesseur, importance des variables
    model_comparison.py       Entraînement et comparaison des modèles
    tuning.py                 Hyperparamètres ajustables
    evaluation.py             Évaluation, analyse par segment
    pricing.py                Tarification : prime pure et commerciale
    maps.py                   Cartographie
    reporting.py              Rapport HTML
    assets/style.css          Thème (couleurs de base dans .streamlit/config.toml)
scripts/demo_tarification.py  Démonstration reproductible
resultats/                    Résultats de la démonstration (générés, versionnés)
tests/                        Tests pytest (tarification, démonstration)
docs/donnees_exemple/         Données simulées et leur générateur
docs/screenshots/             Captures d'écran
.github/workflows/tests.yml   Intégration continue : tests sous Python 3.11 et 3.13
```

## Auteur

Yacoubou KOUMAI - licence MIT
