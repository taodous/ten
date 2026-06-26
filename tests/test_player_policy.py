"""Tests des profils situationnels joueur J6 (`src/models/player_policy.py`).

Couvre l'identité des joueurs, l'attribution des coups au frappeur, le côté de
service, et les tables de profil service / échange (effectifs + fréquences).
"""

import pandas as pd
import pytest

from src.models import player_policy as pp


def _matches():
    # Métadonnées avec un doublon de match_id pour tester le dédoublonnage.
    return pd.DataFrame(
        {
            "match_id": ["m1", "m1"],
            "Player 1": ["Alice", "Alice"],
            "Player 2": ["Bob", "Bob"],
        }
    )


def _points():
    # Alice = Player1, Bob = Player2.
    return pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m1"],
            "Pt": [1, 2, 3],
            "Set1": [0, 0, 0], "Set2": [0, 0, 0],
            "Gm1": [0, 0, 0], "Gm2": [0, 0, 0],
            "Pts": ["0-0", "15-0", "0-0"],
            "TbSet": [0, 0, 0],
            "Svr": [1, 1, 2],                         # Alice, Alice, Bob
            "1st": ["6f1b3f2*", "4r2*", "5b2*"],      # T / wide / body
            "2nd": ["", "", ""],
            "PtWinner": [1, 1, 2],
        }
    )


# --- attach_player_identity ------------------------------------------------

def test_attach_player_identity_dedupes_and_orients():
    df = pp.attach_player_identity(_points(), _matches())
    assert len(df) == 3                              # pas de duplication via le merge
    assert list(df["server_name"]) == ["Alice", "Alice", "Bob"]
    assert list(df["returner_name"]) == ["Bob", "Bob", "Alice"]


# --- _serve_side -----------------------------------------------------------

def test_serve_side_parity():
    srv = pd.Series([0, 1, 2, 3])
    ret = pd.Series([0, 0, 1, 3])  # totaux : 0, 1, 3, 6
    sides = pp._serve_side(srv, ret)
    assert list(sides) == ["deuce", "ad", "ad", "deuce"]


# --- build_shot_table ------------------------------------------------------

def test_build_shot_table_attribution():
    shots = pp.build_shot_table(_points(), _matches())

    # Point 1 : Alice sert côté deuce au T ; son revers (index 2) va côté revers.
    p1 = shots[shots["Pt"] == 1].sort_values("shot_index")
    serve = p1.iloc[0]
    assert serve["hitter"] == "Alice" and serve["role"] == "server"
    assert serve["direction"] == "t" and serve["serve_side"] == "deuce"

    bh = p1[p1["shot_index"] == 2].iloc[0]
    assert bh["hitter"] == "Alice" and bh["role"] == "server"
    assert bh["shot_type"] == "backhand" and bh["direction"] == "bh_side"

    # Le retour (index 1) est frappé par Bob (retourneur).
    ret = p1[p1["shot_index"] == 1].iloc[0]
    assert ret["hitter"] == "Bob" and ret["role"] == "returner"


def test_build_shot_table_serve_side_from_score():
    shots = pp.build_shot_table(_points(), _matches())
    # Point 2 : Alice sert à 15-0 -> côté avantage.
    serve2 = shots[(shots["Pt"] == 2) & (shots["shot_index"] == 0)].iloc[0]
    assert serve2["serve_side"] == "ad" and serve2["direction"] == "wide"


def test_build_shot_table_empty():
    empty = _points().iloc[0:0]
    out = pp.build_shot_table(empty, _matches())
    assert len(out) == 0
    assert "hitter" in out.columns and "serve_side" in out.columns


# --- profils agrégés -------------------------------------------------------

def test_serve_direction_profile_freqs_sum_to_one():
    shots = pp.build_shot_table(_points(), _matches())
    prof = pp.serve_direction_profile(shots, "Alice")
    # Alice sert 2 points : deuce/T et ad/wide.
    deuce = prof[(prof["serve_side"] == "deuce") & (prof["serve_num"] == "1st")]
    assert deuce.iloc[0]["direction"] == "t"
    assert deuce["freq"].sum() == pytest.approx(1.0)
    # Chaque contexte (côté × balle) somme à 1.
    for _, grp in prof.groupby(["serve_side", "serve_num"]):
        assert grp["freq"].sum() == pytest.approx(1.0)


def test_rally_direction_profile_excludes_serve_and_return():
    shots = pp.build_shot_table(_points(), _matches())
    prof = pp.rally_direction_profile(shots, "Alice")
    # Seul coup d'échange d'Alice (index >= 2) : un revers côté revers.
    assert set(prof["shot_type"]) == {"backhand"}
    row = prof.iloc[0]
    assert row["direction"] == "bh_side" and row["n"] == 1


def test_min_samples_filters_small_groups():
    shots = pp.build_shot_table(_points(), _matches())
    # Avec un seuil élevé, aucun contexte ne survit.
    assert len(pp.serve_direction_profile(shots, "Alice", min_samples=99)) == 0


def test_build_profile_counts():
    prof = pp.build_profile(_points(), _matches(), "Alice", min_samples=1)
    assert prof.player == "Alice"
    assert prof.n_serves == 2          # Pt1 + Pt2
    assert prof.n_rally_shots == 1     # un revers d'échange
    assert not prof.serve.empty and not prof.rally.empty
