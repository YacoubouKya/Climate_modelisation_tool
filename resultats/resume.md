# Résultats de la démonstration

Fichier produit par `python scripts/demo_tarification.py` sur les données simulées de
`docs/donnees_exemple/`. Ne pas modifier à la main.

## Données

- 43 840 observations jour x site, 40 sites, 8 communes.
- Apprentissage 2022-2023 : 29 200 observations, 302 inondations (fréquence 1,03 %).
- Test 2024 : 14 640 observations, 251 inondations (fréquence 1,71 %).

## Modèle de fréquence (jour x site)

| Modèle | AUC ROC (test 2024) | AUC PR (test 2024) |
|---|---|---|
| Régression logistique | 0,945 | 0,695 |
| Forêt aléatoire | 0,936 | 0,645 |

Modèle retenu pour la tarification : Régression logistique.

## Tarification 2024 par commune

Coût moyen par commune avec crédibilité k = 10 ; facteur commercial 1,375 = (1 + 10 %) / (1 - 15 % - 5 %). Fréquence non recalée : moyenne prédite 1,74 % pour 1,71 % observée.

- Charge annuelle attendue : 14 849 661 EUR
- Charge annuelle observée : 14 472 037 EUR
- Ratio observé / attendu du portefeuille : 0,97
- Exposition : 21 128 biens
- Prime pure moyenne : 702,84 EUR par bien et par an
- Prime commerciale moyenne : 966,41 EUR par bien et par an

| Commune | Inondations | Crédibilité Z | Charge attendue | Charge observée | Observé / attendu | Prime pure par bien | Prime commerciale par bien |
|---|---|---|---|---|---|---|---|
| Nimes | 103 | 0,91 | 5 003 655 EUR | 4 787 895 EUR | 0,96 | 2 382,69 EUR | 3 276,20 EUR |
| Nantes | 21 | 0,68 | 2 036 833 EUR | 1 959 258 EUR | 0,96 | 848,68 EUR | 1 166,94 EUR |
| Lyon | 18 | 0,64 | 2 015 366 EUR | 2 056 484 EUR | 1,02 | 516,89 EUR | 710,73 EUR |
| Montpellier | 28 | 0,74 | 2 004 627 EUR | 2 255 881 EUR | 1,13 | 771,01 EUR | 1 060,14 EUR |
| Paris | 9 | 0,47 | 1 636 391 EUR | 1 552 526 EUR | 0,95 | 240,65 EUR | 330,89 EUR |
| Sommieres | 42 | 0,81 | 1 146 269 EUR | 1 131 129 EUR | 0,99 | 2 388,06 EUR | 3 283,58 EUR |
| Quimperle | 26 | 0,72 | 576 787 EUR | 516 365 EUR | 0,90 | 887,36 EUR | 1 220,13 EUR |
| Strasbourg | 4 | 0,29 | 429 732 EUR | 212 500 EUR | 0,49 | 195,42 EUR | 268,70 EUR |
