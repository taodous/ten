"""Tests du modèle de Markov V(s) / I(s) (`src/models/markov.py`).

Vérifie les valeurs analytiques de référence, les propriétés de symétrie et de
monotonie, la cohérence V/I, et la cascade de score `_advance`.
"""

import math

import pandas as pd
import pytest

from src.data import score_parser as sp
from src.models import markov as mk


def _state(pts, svr=1, set1=0, set2=0, gm1=0, gm2=0, tbset=1):
    return sp.encode_state(
        pd.Series(
            {"Set1": set1, "Set2": set2, "Gm1": gm1, "Gm2": gm2,
             "Pts": pts, "Svr": svr, "TbSet": tbset}
        )
    )


# --- Niveau jeu ------------------------------------------------------------

def test_prob_win_game_reference_values():
    assert math.isclose(mk.prob_win_game(0.5), 0.5, abs_tol=1e-12)
    # Confronté à la formule fermée de Newton & Aslam (exacte).
    p, q = 0.6, 0.4
    closed = p**4 * (1 + 4 * q + 10 * q * q) + 20 * p**3 * q**3 * (p * p / (p * p + q * q))
    assert math.isclose(mk.prob_win_game(0.6), closed, abs_tol=1e-12)
    assert math.isclose(mk.prob_win_game(0.6), 0.7357, abs_tol=1e-3)


def test_prob_win_game_monotonic_and_bounded():
    vals = [mk.prob_win_game(p) for p in (0.3, 0.4, 0.5, 0.6, 0.7)]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert vals == sorted(vals)


def test_game_win_prob_from_score():
    p = 0.6
    # 40-0 (serveur 3-0) très favorable, 0-40 défavorable (remontée = 3 points
    # d'affilée puis deuce ~ 0.15 avec p=0.6).
    assert mk._game_win_prob(3, 0, p) > 0.95
    assert mk._game_win_prob(0, 3, p) < 0.20
    assert mk._game_win_prob(0, 3, p) < mk._game_win_prob(3, 0, p)
    # Deuce (3-3) : formule fermée p²/(p²+q²).
    expected = p * p / (p * p + (1 - p) ** 2)
    assert math.isclose(mk._game_win_prob(3, 3, p), expected, abs_tol=1e-12)


# --- Symétrie / monotonie set & match --------------------------------------

def test_symmetry_identical_players_is_half():
    # p_serve=s, p_return=1-s => joueurs identiques => 0.5 exactement.
    for s in (0.55, 0.6, 0.7):
        assert math.isclose(mk.prob_win_set(s, 1 - s), 0.5, abs_tol=1e-9)
        assert math.isclose(mk.prob_win_match(s, 1 - s, 3), 0.5, abs_tol=1e-9)
        assert math.isclose(mk.prob_win_match(s, 1 - s, 5), 0.5, abs_tol=1e-9)


def test_match_monotonic_in_serve():
    vals = [mk.prob_win_match(ps, 0.4, 3) for ps in (0.5, 0.6, 0.7, 0.8)]
    assert vals == sorted(vals)


def test_best_of_five_amplifies_favorite():
    ps, pr = 0.68, 0.42
    assert mk.prob_win_match(ps, pr, 5) > mk.prob_win_match(ps, pr, 3) > 0.5


# --- compute_V -------------------------------------------------------------

def test_V_at_start_equals_prob_win_match():
    st = _state("0-0")
    for best_of in (3, 5):
        assert math.isclose(
            mk.compute_V(st, 0.65, 0.40, best_of=best_of),
            mk.prob_win_match(0.65, 0.40, best_of),
            abs_tol=1e-12,
        )


def test_V_perspectives_sum_to_one():
    # Paramètres cohérents : ps2 = 1 - pr1, pr2 = 1 - ps1.
    st = _state("30-15", svr=1, gm1=3, gm2=2, set1=1, set2=0)
    ps1, pr1 = 0.66, 0.39
    v1 = mk.compute_V(st, ps1, pr1, best_of=3, perspective=1)
    v2 = mk.compute_V(st, 1 - pr1, 1 - ps1, best_of=3, perspective=2)
    assert math.isclose(v1 + v2, 1.0, abs_tol=1e-9)


def test_V_decided_match_returns_extreme():
    # Player1 mène 2 sets à 0 en BO3 -> set déjà acquis dans l'état suivant.
    st = _state("0-0", set1=2, set2=0)
    assert mk.compute_V(st, 0.5, 0.5, best_of=3, perspective=1) == 1.0


# --- compute_I -------------------------------------------------------------

def test_I_nonnegative_and_consistent_with_V():
    st = _state("30-30", svr=1, gm1=3, gm2=4)
    ps, pr = 0.64, 0.38
    internal = mk._to_internal(st, 1)
    vw = mk._value_internal(mk._advance(internal, True), ps, pr, 3)
    vl = mk._value_internal(mk._advance(internal, False), ps, pr, 3)
    I = mk.compute_I(st, ps, pr)
    assert I >= 0
    assert math.isclose(I, vw - vl, abs_tol=1e-12)
    # Cohérence V/I : le serveur (P1) gagne le point avec prob p_serve.
    V = mk.compute_V(st, ps, pr)
    assert math.isclose(V, ps * vw + (1 - ps) * vl, abs_tol=1e-12)


def test_break_point_more_important_than_routine_point():
    ps, pr = 0.64, 0.38
    routine = mk.compute_I(_state("15-0", svr=1, gm1=2, gm2=2), ps, pr)
    break_pt = mk.compute_I(_state("30-40", svr=1, gm1=5, gm2=4, set2=1), ps, pr)
    assert break_pt > 3 * routine


# --- point_importance : I(s) situationnel du pipeline (J32) -----------------

def test_point_importance_nonnegative():
    st = _state("30-40", svr=1, gm1=5, gm2=4, set2=1)
    assert mk.point_importance(st) >= 0


def test_point_importance_symmetric_server_returner():
    # Même situation physique (serveur mené 30-40, break point, un set partout en jeux),
    # vue une fois côté P1 serveur puis côté P2 serveur : I(s) doit être identique
    # (I(s) est une propriété du score, évaluée dans un modèle neutre symétrique).
    as_p1 = _state("30-40", svr=1, gm1=5, gm2=4, set2=1)   # P1 sert, mené
    as_p2 = _state("40-30", svr=2, gm1=4, gm2=5, set1=1)   # P2 sert, même score relatif
    assert as_p1["srv_pts"] == as_p2["srv_pts"] == 2
    assert as_p1["ret_pts"] == as_p2["ret_pts"] == 3
    assert mk.point_importance(as_p1) == pytest.approx(mk.point_importance(as_p2))


def test_point_importance_break_point_above_routine():
    routine = mk.point_importance(_state("15-0", svr=1, gm1=2, gm2=2))
    break_pt = mk.point_importance(_state("30-40", svr=1, gm1=5, gm2=4, set2=1))
    assert break_pt > routine


# --- _advance (cascade de score) -------------------------------------------

def test_advance_game_point_increments_games_and_flips_server():
    internal = mk._to_internal(_state("40-0", svr=1, gm1=2, gm2=1), 1)
    nxt = mk._advance(internal, a_wins_point=True)  # P1 conclut le jeu
    assert nxt["a_games"] == 3 and nxt["b_games"] == 1
    assert nxt["a_pts"] == 0 and nxt["b_pts"] == 0
    assert nxt["a_serves"] is not internal["a_serves"]


def test_advance_deuce_to_advantage_and_back():
    internal = mk._to_internal(_state("40-40", svr=1), 1)
    ad = mk._advance(internal, True)         # avantage A
    assert ad["a_pts"] == 4 and ad["b_pts"] == 3
    deuce_again = mk._advance(ad, False)     # retour à deuce
    assert deuce_again["a_pts"] == 3 and deuce_again["b_pts"] == 3


def test_advance_set_point_increments_sets():
    internal = mk._to_internal(_state("40-0", svr=1, gm1=5, gm2=3), 1)
    nxt = mk._advance(internal, True)        # 6-3 -> set gagné
    assert nxt["a_sets"] == 1
    assert nxt["a_games"] == 0 and nxt["b_games"] == 0


def test_advance_six_six_enters_tiebreak():
    internal = mk._to_internal(_state("40-0", svr=1, gm1=5, gm2=6), 1)
    nxt = mk._advance(internal, True)        # 6-6 -> tie-break
    assert nxt["is_tiebreak"] is True
    assert nxt["a_games"] == 6 and nxt["b_games"] == 6
