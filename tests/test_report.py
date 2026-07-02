"""Tests du générateur de rapport 3 blocs (`src/matchup/report.py`, J13).

Vérifie le formatage sourcé, la structure des trois blocs, et la gestion des cas
sans opportunité. Réutilise les `PlayerModel` synthétiques de `test_engine`.
"""

import pandas as pd
import pytest

from src.matchup import report
from tests.test_engine import _add_rally, _model, _x_and_y


# --- helpers de formatage --------------------------------------------------

def test_format_helpers():
    assert report._pct(0.487) == "49%"
    assert report._signed_pts(0.081) == "+8.1 pts"
    assert report._predictability_label(0.5) == "prévisible"
    assert report._predictability_label(1.2) == "modérée"
    assert report._predictability_label(1.5) == "variée"


# --- Bloc 1 ----------------------------------------------------------------

def test_opponent_profile_is_sourced():
    _, y = _x_and_y()
    prof = report.render_opponent_profile(y)
    assert "Profil décisionnel de Y" in prof
    assert "Service" in prof and "Retour" in prof and "Pression" in prof
    assert "n=" in prof                       # chaque assertion sourcée


# --- rapport complet -------------------------------------------------------

def test_full_report_has_three_blocks_and_players():
    x, y = _x_and_y()
    txt = report.generate_report(x, y, min_serve=20, min_return=20, min_freq=0.15)
    for marker in ("Bloc 1", "Bloc 2", "Bloc 3", "X", "Y", "Rapport pré-match"):
        assert marker in txt


def test_report_surfaces_exploit_and_risk():
    x, y = _x_and_y()
    txt = report.generate_report(x, y, min_serve=20, min_return=20, min_freq=0.15)
    # Le corps (body) est la direction exploitable / risquée ; chaque ligne est chiffrée.
    assert "corps" in txt
    assert "pts" in txt and "n=" in txt


def test_no_opportunity_message():
    # Retourneur sans avantage (mêmes taux partout -> edge 0) : aucune opportunité.
    flat = _model("Flat", serve_dirs={"body": (0.5, 60), "wide": (0.5, 60)},
                  return_rates={"body": (0.40, 100), "wide": (0.40, 100)})
    server = _model("Srv", serve_dirs={"body": (0.5, 60), "wide": (0.5, 60)},
                    return_rates={"body": (0.40, 100), "wide": (0.40, 100)})
    txt = report.generate_report(flat, server, min_serve=20, min_return=20, min_freq=0.15)
    assert "Aucune situation nette" in txt


# --- J24 : rapport enrichi (echange + style) -------------------------------

def test_report_includes_rally_and_style_sections():
    x, y = _x_and_y()
    # Y attaque fh depuis "neutre" ; X neutralise bien (assertion d'echange affichable).
    _add_rally(y, [
        {"off_def_band": "neutre", "direction": "fh_side", "n": 60, "n_group": 100, "freq": 0.6},
        {"off_def_band": "neutre", "direction": "bh_side", "n": 40, "n_group": 100, "freq": 0.4},
    ], [], [])
    _add_rally(x, [], [
        {"off_def_band": "neutre", "direction": "fh_side", "n": 120, "win_rate": 0.58},
        {"off_def_band": "neutre", "direction": "bh_side", "n": 120, "win_rate": 0.45},
    ], [
        {"off_def_band": "neutre", "direction": "fh_side", "n": 1000, "win_rate": 0.50},
        {"off_def_band": "neutre", "direction": "bh_side", "n": 1000, "win_rate": 0.50},
    ])
    # Style de Y (off/def + palette) pour le Bloc 1.
    y.off_def = pd.DataFrame([
        {"off_def_band": "neutre", "n": 80, "freq": 0.8},
        {"off_def_band": "filet", "n": 20, "freq": 0.2},
    ])
    y.palette = pd.DataFrame([
        {"game_phase": "filet", "skill_type": "volee", "n": 18, "n_group": 20, "freq": 0.9},
    ])
    txt = report.generate_report(x, y, min_serve=20, min_return=20, min_freq=0.15,
                                 floor=30, min_rally=10)
    # Bloc 1 enrichi : section style.
    assert "Style" in txt and "Position de contact" in txt
    # Bloc 2 : section echange avec une assertion sourcee.
    assert "## En échange" in txt
    assert "depuis une position" in txt and "n=" in txt


# --- J34 : intervalle de confiance de Wilson dans le rapport -----------------

def test_report_includes_wilson_ci_without_breaking_format():
    x, y = _x_and_y()
    txt = report.generate_report(x, y, min_serve=20, min_return=20, min_freq=0.15)
    assert "IC90%" in txt
    # Le format historique reste intact (n=, pts, structure 3 blocs).
    for marker in ("Bloc 1", "Bloc 2", "Bloc 3", "n=", "pts"):
        assert marker in txt


def test_report_ci_label_reflects_custom_confidence():
    x, y = _x_and_y()
    txt = report.generate_report(x, y, min_serve=20, min_return=20, min_freq=0.15, confidence=0.99)
    assert "IC99%" in txt
    assert "IC90%" not in txt


# --- J35 : significativité bootstrap des edges dans le rapport ---------------

def test_report_marks_nonsignificant_edge():
    # Petits effectifs, edge modeste (5 pts) -> au moins une situation marquée
    # non significative (l'IC bootstrap contient 0) plutôt que présentée comme
    # un avantage certain.
    x, y = _x_and_y()
    txt = report.generate_report(x, y, min_serve=20, min_return=20, min_freq=0.15)
    assert "NON SIGNIFICATIF" in txt


def test_report_does_not_mark_significant_edge():
    # Edge net (15 pts) sur de gros effectifs -> aucune mention "non significatif".
    pop = {"body": (0.45, 5000), "wide": (0.35, 5000)}
    x = _model("X", serve_dirs={"body": (0.5, 300), "wide": (0.5, 300)},
               return_rates={"body": (0.70, 3000), "wide": (0.30, 3000)}, pop_rates=pop)
    y = _model("Y", serve_dirs={"body": (0.5, 300), "wide": (0.5, 300)},
               return_rates={"body": (0.75, 3000), "wide": (0.35, 3000)}, pop_rates=pop)
    txt = report.generate_report(x, y, min_serve=20, min_return=20, min_freq=0.15)
    assert "NON SIGNIFICATIF" not in txt
