"""Tests des calculs de tarification (climatool/pricing.py).

Chaque cas utilise un petit jeu de données construit à la main, dont le résultat
attendu se vérifie de tête.
"""

import numpy as np
import pandas as pd
import pytest

from climatool import pricing


@pytest.fixture
def portefeuille() -> pd.DataFrame:
    """Deux segments sans date : A (4 observations, 2 sinistres), B (2 observations, 1 sinistre)."""
    return pd.DataFrame({
        "segment": ["A", "A", "A", "A", "B", "B"],
        "evenement": [1, 1, 0, 0, 1, 0],
        "cout": [100.0, 300.0, 0.0, 0.0, 1000.0, 0.0],
    })


# Chargements

def test_facteur_commercial_par_defaut():
    # (1 + 10 %) / (1 - 15 % - 5 %) = 1,10 / 0,80
    assert pricing.Loadings().commercial_factor() == pytest.approx(1.375)


def test_facteur_commercial_sans_chargement():
    assert pricing.Loadings(security=0, fees=0, margin=0).commercial_factor() == pytest.approx(1.0)


def test_frais_et_marge_a_100_pourcent_refuses():
    with pytest.raises(ValueError):
        pricing.Loadings(fees=0.6, margin=0.4).commercial_factor()


# Coût moyen et crédibilité

def test_cout_moyen_global(portefeuille):
    # Moyenne des trois sinistres : (100 + 300 + 1000) / 3
    assert pricing.observed_severity(portefeuille, "evenement", "cout") == pytest.approx(1400 / 3)


def test_cout_moyen_par_segment_sans_credibilite(portefeuille):
    cout = pricing.observed_severity(portefeuille, "evenement", "cout", "segment")
    assert cout["A"] == pytest.approx(200.0)
    assert cout["B"] == pytest.approx(1000.0)


def test_cout_moyen_par_segment_avec_credibilite(portefeuille):
    # k = 2 : Z_A = 2 / 4, Z_B = 1 / 3, coût global 1400 / 3
    cout = pricing.observed_severity(portefeuille, "evenement", "cout", "segment", credibility_k=2)
    global_ = 1400 / 3
    assert cout["A"] == pytest.approx(0.5 * 200 + 0.5 * global_)
    assert cout["B"] == pytest.approx(1000 / 3 + 2 / 3 * global_)


def test_segment_sans_sinistre_recoit_le_cout_global(portefeuille):
    df = pd.concat([portefeuille, pd.DataFrame({"segment": ["C"], "evenement": [0], "cout": [0.0]})])
    cout = pricing.observed_severity(df, "evenement", "cout", "segment", credibility_k=2)
    assert cout["C"] == pytest.approx(1400 / 3)


def test_aucun_sinistre_refuse(portefeuille):
    with pytest.raises(ValueError):
        pricing.observed_severity(portefeuille.assign(evenement=0), "evenement", "cout")


def test_poids_de_credibilite(portefeuille):
    z = pricing.credibility_weights(portefeuille, "evenement", "segment", credibility_k=2)
    assert z["A"] == pytest.approx(0.5)
    assert z["B"] == pytest.approx(1 / 3)


# Durée d'observation

def test_duree_sans_date_vaut_un_an(portefeuille):
    assert pricing.number_of_years(portefeuille, None) == 1.0
    assert pricing.number_of_years(portefeuille, "date_absente") == 1.0


def test_duree_annee_bissextile():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", "2024-12-31", freq="D")})
    assert pricing.number_of_years(df, "date") == pytest.approx(366 / 365.25)


def test_duree_dates_illisibles_vaut_un_an():
    assert pricing.number_of_years(pd.DataFrame({"date": ["inconnue", None]}), "date") == 1.0


# Tableau de tarification

def test_charge_attendue_et_ratio(portefeuille):
    proba = np.full(len(portefeuille), 0.5)
    table = pricing.price_portfolio(portefeuille, proba, "evenement", cost_col="cout", segment_col="segment",
                                    severity_by_segment=True, recalibrate=False)
    # A : 4 x 0,5 x 200 = 400 ; B : 2 x 0,5 x 1000 = 1000 (un an, pas d'exposition)
    assert table.loc["A", "Charge annuelle attendue"] == pytest.approx(400)
    assert table.loc["B", "Charge annuelle attendue"] == pytest.approx(1000)
    assert table.loc["A", "Charge annuelle observée"] == pytest.approx(400)
    assert table.loc["A", "Ratio observé / attendu"] == pytest.approx(1.0)
    assert table.loc["A", "Fréquence observée"] == pytest.approx(0.5)
    # Sans exposition, la prime pure est la charge annuelle du segment
    assert table.loc["B", "Prime pure par unité"] == pytest.approx(1000)
    assert table.loc["B", "Prime commerciale par unité"] == pytest.approx(1000 * 1.375)
    # Tri par charge attendue décroissante
    assert list(table.index) == ["B", "A"]


def test_recalage_de_la_frequence(portefeuille):
    # Probabilité prédite 0,2 partout, fréquence observée 3 / 6 : recalage à 0,5
    proba = np.full(len(portefeuille), 0.2)
    table = pricing.price_portfolio(portefeuille, proba, "evenement", cost_col="cout", recalibrate=True)
    assert table["Fréquence modélisée"].iloc[0] == pytest.approx(0.5)


def test_recalage_borne_a_un():
    df = pd.DataFrame({"evenement": [1, 1], "cout": [10.0, 10.0]})
    # Facteur de recalage 1 / 0,5 = 2 : la probabilité 0,9 devient 1, pas 1,8
    table = pricing.price_portfolio(df, np.array([0.9, 0.1]), "evenement", cost_col="cout", recalibrate=True)
    assert table["Fréquence modélisée"].iloc[0] == pytest.approx((1.0 + 0.2) / 2)


def test_colonne_credibilite_presente_seulement_si_k_positif(portefeuille):
    proba = np.full(len(portefeuille), 0.5)
    avec = pricing.price_portfolio(portefeuille, proba, "evenement", cost_col="cout", segment_col="segment",
                                   severity_by_segment=True, credibility_k=2, recalibrate=False)
    sans = pricing.price_portfolio(portefeuille, proba, "evenement", cost_col="cout", segment_col="segment",
                                   severity_by_segment=True, credibility_k=0, recalibrate=False)
    assert avec.loc["A", "Crédibilité Z"] == pytest.approx(0.5)
    assert "Crédibilité Z" not in sans


def test_exposition_sommee_par_segment_et_moyennee_sur_les_dates():
    # Segment A : deux sites (10 et 30 biens) observés deux jours -> exposition 40 biens
    df = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
        "segment": ["A"] * 4,
        "evenement": [1, 0, 0, 0],
        "cout": [800.0, 0.0, 0.0, 0.0],
        "biens": [10, 30, 10, 30],
    })
    proba = np.full(4, 0.25)
    table = pricing.price_portfolio(df, proba, "evenement", cost_col="cout", segment_col="segment",
                                    exposure_col="biens", date_col="date", recalibrate=False)
    annees = 2 / 365.25
    charge = 4 * 0.25 * 800 / annees
    assert table.loc["A", "Exposition"] == pytest.approx(40)
    assert table.loc["A", "Charge annuelle attendue"] == pytest.approx(charge)
    assert table.loc["A", "Prime pure par unité"] == pytest.approx(charge / 40)


def test_cout_moyen_saisi(portefeuille):
    proba = np.full(len(portefeuille), 0.5)
    table = pricing.price_portfolio(portefeuille, proba, "evenement", average_cost=500.0, recalibrate=False)
    assert table["Charge annuelle attendue"].iloc[0] == pytest.approx(6 * 0.5 * 500)
    assert "Charge annuelle observée" not in table


def test_ni_colonne_de_cout_ni_cout_moyen_refuse(portefeuille):
    with pytest.raises(ValueError):
        pricing.price_portfolio(portefeuille, np.full(len(portefeuille), 0.5), "evenement")


# Totaux du portefeuille

def test_totaux_du_portefeuille():
    df = pd.DataFrame({
        "segment": ["A", "A", "B", "B"],
        "evenement": [1, 0, 1, 0],
        "cout": [100.0, 0.0, 300.0, 0.0],
        "biens": [10, 10, 30, 30],
    })
    proba = np.full(4, 0.5)
    table = pricing.price_portfolio(df, proba, "evenement", cost_col="cout", segment_col="segment",
                                    exposure_col="biens", severity_by_segment=True, recalibrate=False)
    totaux = pricing.portfolio_totals(table)
    # Charges attendues : A = 2 x 0,5 x 100 = 100 ; B = 2 x 0,5 x 300 = 300 ; exposition 10 + 30
    assert totaux["charge_attendue"] == pytest.approx(400)
    assert totaux["charge_observee"] == pytest.approx(400)
    assert totaux["exposition"] == pytest.approx(40)
    assert totaux["prime_pure_moyenne"] == pytest.approx(10)
    assert totaux["prime_commerciale_moyenne"] == pytest.approx(10 * 1.375)
