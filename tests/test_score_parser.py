"""Tests de l'encodage du score en état de Markov (`src/data/score_parser.py`).

Couvre la détection de tie-break (y compris cas ambigus et tie-breaks longs), la
normalisation du score de point relative au serveur (Deuce / Ad), et la
construction de l'état complet.
"""

import pandas as pd

from src.data import score_parser as sp


# --- is_tiebreak_point -----------------------------------------------------

def test_normal_game_scores_not_tiebreak():
    for pts in ("0-0", "15-0", "30-15", "40-40", "AD-40", "40-AD", "0-40"):
        assert sp.is_tiebreak_point(pts, gm1=3, gm2=2, tbset=1) is False


def test_numeric_scores_are_tiebreak():
    for pts in ("1-0", "6-3", "7-6", "2-3"):
        assert sp.is_tiebreak_point(pts, gm1=6, gm2=6, tbset=1) is True


def test_long_tiebreak_with_fifteen_token():
    # "15-14" : le 15 est un score de tie-break, pas un point de jeu.
    assert sp.is_tiebreak_point("15-14", gm1=6, gm2=6, tbset=1) is True
    assert sp.is_tiebreak_point("15-16", gm1=6, gm2=6, tbset=1) is True


def test_zero_zero_disambiguation_by_game_context():
    # "0-0" au début d'un jeu => pas tie-break.
    assert sp.is_tiebreak_point("0-0", gm1=0, gm2=0, tbset=1) is False
    # "0-0" au jeu décisif 6-6 d'un set à tie-break => tie-break.
    assert sp.is_tiebreak_point("0-0", gm1=6, gm2=6, tbset=1) is True


def test_advantage_set_at_six_six_is_normal():
    # Set à avantages (TbSet=0) : à 6-6 on joue un jeu normal, pas un tie-break.
    assert sp.is_tiebreak_point("30-15", gm1=6, gm2=6, tbset=0) is False
    assert sp.is_tiebreak_point("0-0", gm1=6, gm2=6, tbset=0) is False


def test_super_tiebreak_deciding_set():
    # Super tie-break décisif (jeux à 0-0, points numériques).
    assert sp.is_tiebreak_point("5-3", gm1=0, gm2=0, tbset=1) is True


def test_fifteen_zero_never_tiebreak():
    # "15-0" est un score de jeu impossible en tie-break.
    assert sp.is_tiebreak_point("15-0", gm1=6, gm2=6, tbset=1) is False


# --- parse_point_score (relatif au serveur) --------------------------------

def test_deuce_and_advantage_labels():
    assert sp.parse_point_score("40-40", server=1) == sp.DEUCE
    # AD-40 = avantage Player1.
    assert sp.parse_point_score("AD-40", server=1) == sp.AD_IN   # P1 sert
    assert sp.parse_point_score("AD-40", server=2) == sp.AD_OUT  # P1 retourne
    # 40-AD = avantage Player2.
    assert sp.parse_point_score("40-AD", server=2) == sp.AD_IN
    assert sp.parse_point_score("40-AD", server=1) == sp.AD_OUT


def test_numeric_score_is_server_relative():
    assert sp.parse_point_score("30-15", server=1) == "30-15"
    assert sp.parse_point_score("30-15", server=2) == "15-30"


def test_tiebreak_score_server_relative():
    assert sp.parse_point_score("6-3", server=1, is_tiebreak=True) == "6-3"
    assert sp.parse_point_score("6-3", server=2, is_tiebreak=True) == "3-6"


# --- encode_state ----------------------------------------------------------

def _row(**kw):
    base = {"Set1": 0, "Set2": 0, "Gm1": 0, "Gm2": 0, "Pts": "0-0", "Svr": 1, "TbSet": 1}
    base.update(kw)
    return pd.Series(base)


def test_encode_state_fields_and_defaults():
    state = sp.encode_state(_row(Pts="30-15", Svr=1, Gm1=2, Gm2=1))
    assert state["pts"] == "30-15"
    assert state["server"] == 1
    assert state["is_tiebreak"] is False
    assert state["phase"] == "serve"
    assert state["rally_index"] == 0
    assert state["srv_pts"] == 2 and state["ret_pts"] == 1


def test_encode_state_server_orientation():
    # Player2 sert : jeux/sets/points orientés serveur (Player2).
    state = sp.encode_state(_row(Set1=1, Set2=0, Gm1=4, Gm2=2, Pts="30-15", Svr=2))
    assert state["srv_games"] == 2 and state["ret_games"] == 4
    assert state["srv_sets"] == 0 and state["ret_sets"] == 1
    # "30-15" vu par le serveur Player2 -> serveur 15, retourneur 30.
    assert state["pts"] == "15-30"
    assert state["srv_pts"] == 1 and state["ret_pts"] == 2


def test_encode_state_tiebreak_point_counts():
    state = sp.encode_state(_row(Gm1=6, Gm2=6, Pts="7-5", Svr=1, TbSet=1))
    assert state["is_tiebreak"] is True
    assert state["srv_pts"] == 7 and state["ret_pts"] == 5


# --- encode_states ---------------------------------------------------------

def test_encode_states_aligned_dataframe():
    points = pd.DataFrame(
        {
            "Set1": [0, 0], "Set2": [0, 0], "Gm1": [0, 6], "Gm2": [0, 6],
            "Pts": ["40-40", "3-2"], "Svr": [1, 2], "TbSet": [1, 1],
        }
    )
    states = sp.encode_states(points)
    assert len(states) == 2
    assert list(states.index) == list(points.index)
    assert states.loc[0, "pts"] == sp.DEUCE
    assert bool(states.loc[1, "is_tiebreak"]) is True
