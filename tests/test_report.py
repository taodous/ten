"""Tests du générateur de rapport 3 blocs (`src/matchup/report.py`, J13).

Vérifie le formatage sourcé, la structure des trois blocs, et la gestion des cas
sans opportunité. Réutilise les `PlayerModel` synthétiques de `test_engine`.
"""

import pytest

from src.matchup import report
from tests.test_engine import _model, _x_and_y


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
