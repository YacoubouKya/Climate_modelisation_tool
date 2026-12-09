"""Démonstration reproductible : de la donnée simulée à la prime inondation par commune.

Enchaîne, sans interface, les étapes de l'application avec les fonctions du package
`climatool` :
1. chargement des quatre sources de `docs/donnees_exemple/` et fusion ;
2. prétraitement : pluie cumulée sur 3 et 7 jours, calculée site par site ;
3. modèle de fréquence d'inondation (jour x site) : régression logistique et forêt
   aléatoire, apprises sur 2022-2023 et évaluées sur 2024 (AUC ROC, AUC PR) ;
4. tarification de l'année 2024 par commune avec le meilleur modèle : recalage de la
   fréquence non recalée (le modèle est appris sans pondération des classes), coût
   moyen par commune avec crédibilité (k = 10), chargements de sécurité 10 %,
   frais 15 %, marge 5 %.

La fréquence de 2024 est donc prédite hors échantillon. Le coût moyen, lui, est estimé
sur les sinistres de 2024 : le ratio observé / attendu contrôle la fréquence prédite,
ce n'est pas un contrôle a posteriori complet.

Les résultats sont écrits dans `resultats/` (fichiers versionnés). Les données sont
simulées : les chiffres illustrent la méthode, ils ne décrivent aucun portefeuille réel.

Usage, depuis la racine du dépôt : python scripts/demo_tarification.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from climatool import pricing  # noqa: E402
from climatool.data_utils import merge_dataframes  # noqa: E402
from climatool.model_utils import build_preprocessor  # noqa: E402
from climatool.preprocessing import basic_climate_preprocessing  # noqa: E402

DONNEES = RACINE / "docs" / "donnees_exemple"
SORTIE = RACINE / "resultats"

CIBLE = "inondation"
COUT = "cout_sinistre"
SEGMENT = "zone"
EXPOSITION = "nb_biens"
DATE = "date"
DEBUT_TEST = "2024-01-01"
VARIABLES = [
    "precipitation", "precipitation_cumul_3", "precipitation_cumul_7", "temperature", "humidite",
    "altitude", "distance_cours_eau_m", "zone_inondable", "type_zone",
]
CHARGEMENTS = pricing.Loadings(security=0.10, fees=0.15, margin=0.05)
CREDIBILITE_K = 10.0


def preparer_donnees() -> pd.DataFrame:
    """Fusion des quatre sources puis cumuls de pluie par site."""
    sources = [pd.read_csv(DONNEES / f"{nom}.csv") for nom in ("climat", "geographie", "exposition", "evenements")]
    fusion = merge_dataframes(sources, how="inner")
    donnees, _ = basic_climate_preprocessing(
        fusion, date_col=DATE, id_cols=["site"], add_cumul=True, cumul_cols=["precipitation"], windows=[3, 7],
    )
    return donnees


def modeles() -> dict:
    return {
        "Régression logistique": LogisticRegression(max_iter=1000),
        "Forêt aléatoire": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=50, random_state=42, n_jobs=1,
        ),
    }


def executer(sortie: Path = SORTIE) -> dict:
    donnees = preparer_donnees()
    apprentissage = donnees[donnees[DATE] < DEBUT_TEST]
    test = donnees[donnees[DATE] >= DEBUT_TEST].copy()
    X_app, y_app = apprentissage[VARIABLES], apprentissage[CIBLE]
    X_test, y_test = test[VARIABLES], test[CIBLE]

    scores, pipelines = [], {}
    for nom, modele in modeles().items():
        pipe = Pipeline([("preprocessor", build_preprocessor(X_app)), ("model", modele)])
        pipe.fit(X_app, y_app)
        proba = pipe.predict_proba(X_test)[:, 1]
        scores.append({
            "Modèle": nom,
            "AUC ROC (test 2024)": roc_auc_score(y_test, proba),
            "AUC PR (test 2024)": average_precision_score(y_test, proba),
        })
        pipelines[nom] = pipe
    scores = pd.DataFrame(scores).sort_values("AUC ROC (test 2024)", ascending=False).reset_index(drop=True)
    meilleur = scores.loc[0, "Modèle"]

    proba_test = pipelines[meilleur].predict_proba(X_test)[:, 1]
    tarif = pricing.price_portfolio(
        test, proba_test, CIBLE, cost_col=COUT, segment_col=SEGMENT, exposure_col=EXPOSITION, date_col=DATE,
        severity_by_segment=True, loadings=CHARGEMENTS, recalibrate=False, credibility_k=CREDIBILITE_K,
    )
    totaux = pricing.portfolio_totals(tarif)

    sortie.mkdir(parents=True, exist_ok=True)
    scores.round(4).to_csv(sortie / "scores_modeles.csv", index=False)
    tarif.round(4).to_csv(sortie / "tarification_2024.csv")
    (sortie / "resume.md").write_text(resume(donnees, apprentissage, test, scores, meilleur, tarif, totaux,
                                             float(proba_test.mean())),
                                      encoding="utf-8")
    return {"scores": scores, "meilleur": meilleur, "tarification": tarif, "totaux": totaux}


def _nombre(x: float, decimales: int = 0) -> str:
    """Format français : espace pour les milliers, virgule décimale."""
    return f"{x:,.{decimales}f}".replace(",", " ").replace(".", ",")


def _euros(x: float, decimales: int = 0) -> str:
    return _nombre(x, decimales) + " EUR"


def resume(donnees, apprentissage, test, scores, meilleur, tarif, totaux, proba_moyenne) -> str:
    lignes = [
        "# Résultats de la démonstration",
        "",
        "Fichier produit par `python scripts/demo_tarification.py` sur les données simulées de",
        "`docs/donnees_exemple/`. Ne pas modifier à la main.",
        "",
        "## Données",
        "",
        f"- {_nombre(len(donnees))} observations jour x site, {donnees['site'].nunique()} sites, "
        f"{donnees[SEGMENT].nunique()} communes.",
        f"- Apprentissage 2022-2023 : {_nombre(len(apprentissage))} observations, "
        f"{int(apprentissage[CIBLE].sum())} inondations (fréquence {_nombre(100 * apprentissage[CIBLE].mean(), 2)} %).",
        f"- Test 2024 : {_nombre(len(test))} observations, {int(test[CIBLE].sum())} inondations "
        f"(fréquence {_nombre(100 * test[CIBLE].mean(), 2)} %).",
        "",
        "## Modèle de fréquence (jour x site)",
        "",
        "| Modèle | AUC ROC (test 2024) | AUC PR (test 2024) |",
        "|---|---|---|",
    ]
    for _, r in scores.iterrows():
        lignes.append(f"| {r['Modèle']} | {_nombre(r['AUC ROC (test 2024)'], 3)} | {_nombre(r['AUC PR (test 2024)'], 3)} |")
    lignes += [
        "",
        f"Modèle retenu pour la tarification : {meilleur}.",
        "",
        "## Tarification 2024 par commune",
        "",
        f"Coût moyen par commune avec crédibilité k = {CREDIBILITE_K:g} ; facteur commercial "
        f"{_nombre(CHARGEMENTS.commercial_factor(), 3)} = (1 + 10 %) / (1 - 15 % - 5 %). Fréquence "
        f"non recalée : moyenne prédite {_nombre(100 * proba_moyenne, 2)} % pour "
        f"{_nombre(100 * test[CIBLE].mean(), 2)} % observée.",
        "",
        f"- Charge annuelle attendue : {_euros(totaux['charge_attendue'])}",
        f"- Charge annuelle observée : {_euros(totaux['charge_observee'])}",
        f"- Ratio observé / attendu du portefeuille : {_nombre(totaux['charge_observee'] / totaux['charge_attendue'], 2)}",
        f"- Exposition : {_nombre(totaux['exposition'])} biens",
        f"- Prime pure moyenne : {_euros(totaux['prime_pure_moyenne'], 2)} par bien et par an",
        f"- Prime commerciale moyenne : {_euros(totaux['prime_commerciale_moyenne'], 2)} par bien et par an",
        "",
        "| Commune | Inondations | Crédibilité Z | Charge attendue | Charge observée | Observé / attendu "
        "| Prime pure par bien | Prime commerciale par bien |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for commune, r in tarif.iterrows():
        lignes.append(
            f"| {commune} | {int(r['Événements observés'])} | {_nombre(r['Crédibilité Z'], 2)} "
            f"| {_euros(r['Charge annuelle attendue'])} | {_euros(r['Charge annuelle observée'])} "
            f"| {_nombre(r['Ratio observé / attendu'], 2)} | {_euros(r['Prime pure par unité'], 2)} "
            f"| {_euros(r['Prime commerciale par unité'], 2)} |"
        )
    return "\n".join(lignes) + "\n"


if __name__ == "__main__":
    resultats = executer()
    print(resultats["scores"].to_string(index=False))
    print((SORTIE / "resume.md").read_text(encoding="utf-8"))
