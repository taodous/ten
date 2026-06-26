"""Tests du modèle joueur agrégé (`src/models/player_model.py`, J11).

Couvre l'entropie de prévisibilité, la force de retour, et l'assemblage complet
d'un `PlayerModel` sur un jeu de données synthétique.
"""

import numpy as np
import pandas as pd
import pytest

from src.models import player_model as pm


# --- helpers ---------------------------------------------------------------

def _toy_matches():
    return pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "Player 1": ["Alice", "Carol"],
            "Player 2": ["Bob", "Dave"],
        }
    )


def _toy_points():
    rows = [
        # m1 — Alice sert (wide, wide, t) et gagne ; Bob sert (body perdu par Alice, wide gagné).
        ("m1", 1, 0, 0, "0-0", 1, "4f1*", 1),
        ("m1", 2, 0, 0, "15-0", 1, "4r2*", 1),
        ("m1", 3, 0, 0, "30-0", 1, "6f2*", 1),
        ("m1", 4, 1, 0, "0-0", 2, "5b1*", 2),   # Bob sert body -> Alice (retour) perd
        ("m1", 5, 1, 0, "0-15", 2, "4f3*", 1),  # Bob sert wide -> Alice (retour) gagne
        # m2 — autres joueurs (référence de population, hors matchs d'Alice).
        ("m2", 1, 0, 0, "0-0", 1, "4f1*", 1),
        ("m2", 2, 0, 0, "15-0", 1, "6f2*", 2),
        ("m2", 3, 1, 0, "0-0", 2, "5b1*", 1),
        ("m2", 4, 1, 0, "0-15", 2, "4f3*", 2),
    ]
    df = pd.DataFrame(
        rows, columns=["match_id", "Pt", "Gm1", "Gm2", "Pts", "Svr", "1st", "PtWinner"]
    )
    df["Set1"] = 0
    df["Set2"] = 0
    df["TbSet"] = 0
    df["2nd"] = ""
    return df


# --- _entropy --------------------------------------------------------------

def test_entropy_uniform_and_degenerate():
    assert pm._entropy(np.array([1 / 3, 1 / 3, 1 / 3])) == pytest.approx(np.log2(3))
    assert pm._entropy(np.array([1.0, 0.0, 0.0])) == pytest.approx(0.0)


# --- intégration PlayerModel ----------------------------------------------

def test_build_player_model_structure_and_counts():
    points, matches = _toy_points(), _toy_matches()
    refs = pm.build_references(points, matches)
    model = pm.build_player_model("Alice", refs, points, matches, min_samples=1)

    assert model.player == "Alice"
    assert model.n_serves == 3                     # 3 services décodés (wide, wide, t)
    assert model.n_returns == 2                    # 2 services de Bob retournés

    # Force de retour : Alice a affronté body (perdu) et wide (gagné).
    rv = model.return_value.set_index("direction")["win_rate"].to_dict()
    assert rv["body"] == pytest.approx(0.0)
    assert rv["wide"] == pytest.approx(1.0)

    # Tendances et prévisibilité non vides ; entropie finie.
    assert not model.serve_profile.empty
    assert not model.serve_predictability.empty
    assert model.serve_predictability["entropy"].notna().all()

    # Valeur de service : Alice gagne tous ses services -> win_rate = 1.
    assert (model.serve_value["win_rate"] == 1.0).all()


def test_pressure_profile_columns_and_leakage_guard():
    points, matches = _toy_points(), _toy_matches()
    refs = pm.build_references(points, matches)
    model = pm.build_player_model("Alice", refs, points, matches, min_samples=1)

    pp_df = model.pressure_profile
    for col in ("high_pressure", "n", "shot_iq_cost", "vacc", "sq"):
        assert col in pp_df.columns
    # Aucune ligne de pression dans ce jeu de test : tout en normal.
    assert pp_df["n"].sum() == model.n_serves
