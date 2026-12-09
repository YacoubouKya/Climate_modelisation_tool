"""Vérifie que la démonstration tourne et reproduit exactement les résultats versionnés."""

import importlib.util
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]


def _charger_demo():
    spec = importlib.util.spec_from_file_location("demo_tarification", RACINE / "scripts" / "demo_tarification.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_reproduit_les_resultats_versionnes(tmp_path):
    demo = _charger_demo()
    resultats = demo.executer(sortie=tmp_path)
    assert resultats["tarification"]["Exposition"].sum() > 0
    # Le résumé cité dans le README doit être identique au caractère près.
    attendu = (RACINE / "resultats" / "resume.md").read_text(encoding="utf-8")
    obtenu = (tmp_path / "resume.md").read_text(encoding="utf-8")
    assert obtenu == attendu, "resume.md diffère des résultats versionnés : relancer la démonstration."
    # Tableaux détaillés : tolérance relative pour les écarts d'arrondi entre machines.
    for nom in ("tarification_2024.csv", "scores_modeles.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / nom), pd.read_csv(RACINE / "resultats" / nom), rtol=1e-6)
