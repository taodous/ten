"""Tests du module Shot Quality (`src/models/shot_quality.py`).

Couvre les opérations atomiques (SQ, Shot IQ, Point Quality), le modèle de
valeur intra-point, la trajectoire de point et l'intégration sur un match.
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.models import action_value as av
from src.models import player_policy as pp
from src.models import shot_quality as sq


# --- Opérations atomiques --------------------------------------------------

def test_shot_quality_and_iq():
    assert sq.shot_quality(0.4, 0.7) == pytest.approx(0.3)
    assert sq.shot_iq(0.8, 0.6) == pytest.approx(0.2)


def test_point_quality_peak():
    assert sq.point_quality([0.5, 0.7, 0.6, 1.0], method="peak") == pytest.approx(0.5)


def test_point_quality_discounted_telescopes_without_discount():
    # Avec γ=1 la somme actualisée vaut v_final - v_0 (télescopage).
    seq = [0.5, 0.6, 0.4, 1.0]
    orig = sq.GAMMA
    sq.GAMMA = 1.0
    try:
        assert sq.point_quality(seq, method="discounted") == pytest.approx(seq[-1] - seq[0])
    finally:
        sq.GAMMA = orig


def test_point_quality_errors():
    with pytest.raises(ValueError):
        sq.point_quality([], method="peak")
    with pytest.raises(ValueError):
        sq.point_quality([0.5], method="unknown")


# --- RallyValueModel -------------------------------------------------------

def _synthetic_points():
    # Mélange : aces (serveur gagne en 1 coup), échanges perdus par le serveur.
    rows = []
    for _ in range(60):
        rows.append({"1st": "6*", "2nd": "", "Svr": 1, "PtWinner": 1})       # ace P1
    for _ in range(60):
        rows.append({"1st": "4f1b3f1@", "2nd": "", "Svr": 1, "PtWinner": 2})  # P1 sert, perd long rallye
    return pd.DataFrame(rows)


def test_rally_value_model_fit_and_value():
    model = sq.RallyValueModel(min_samples=1).fit(_synthetic_points())
    # base = part de points gagnés par le serveur = 50 %.
    assert model.base == pytest.approx(0.5, abs=1e-9)
    # Après 1 coup, la moitié sont des aces gagnés -> valeur >= base.
    assert model.value(0) == pytest.approx(0.5, abs=1e-9)
    # En échange long (>=4 coups), seuls les points perdus subsistent -> valeur ~0.
    assert model.value(4) < 0.2


def test_value_clamps_out_of_range_index():
    model = sq.RallyValueModel(min_samples=1).fit(_synthetic_points())
    assert model.value(-5) == model.value(0)
    assert model.value(9999) == model._curve[-1]


# --- point_value_trajectory ------------------------------------------------

def test_trajectory_length_and_terminal_jump():
    model = sq.RallyValueModel(min_samples=1).fit(_synthetic_points())
    traj_win = sq.point_value_trajectory(4, server_won=True, model=model)
    assert len(traj_win) == 5            # n_shots + 1
    assert traj_win[-1] == 1.0           # saut terminal vers l'issue
    traj_loss = sq.point_value_trajectory(4, server_won=False, model=model)
    assert traj_loss[-1] == 0.0


def test_trajectory_telescopes_to_outcome_minus_base():
    model = sq.RallyValueModel(min_samples=1).fit(_synthetic_points())
    traj = sq.point_value_trajectory(5, server_won=True, model=model)
    total = sum(traj[t] - traj[t - 1] for t in range(1, len(traj)))
    assert total == pytest.approx(1.0 - model.base)


def test_trajectory_empty_for_zero_shots():
    model = sq.RallyValueModel(min_samples=1).fit(_synthetic_points())
    assert sq.point_value_trajectory(0, True, model) == []


# --- estimation params + intégration --------------------------------------

def test_estimate_serve_return():
    points = pd.DataFrame(
        {"Svr": [1, 1, 2, 2], "PtWinner": [1, 2, 1, 2]}
    )
    p1s, p1r = sq.estimate_serve_return(points)
    assert p1s == pytest.approx(0.5)   # 1 gagné / 2 servis par P1
    assert p1r == pytest.approx(0.5)   # 1 gagné / 2 sur service P2


def test_server_params_two_player_consistency():
    p1s, p1r = 0.7, 0.4
    assert sq._server_params(1, p1s, p1r) == (0.7, 0.4)
    # P2 sert : (1 - p1_return, 1 - p1_serve).
    assert sq._server_params(2, p1s, p1r) == pytest.approx((0.6, 0.3))


def _mini_match():
    return pd.DataFrame(
        {
            "match_id": ["m"] * 4,
            "Pt": [1, 2, 3, 4],
            "Set1": [0, 0, 0, 0], "Set2": [0, 0, 0, 0],
            "Gm1": [0, 1, 1, 2], "Gm2": [0, 0, 1, 1],
            "Pts": ["0-0", "0-0", "0-0", "0-0"],
            "TbSet": [1, 1, 1, 1],
            "Svr": [1, 2, 1, 2],
            "1st": ["6*", "4f1b3f1@", "6f3*", "4b2n@"],
            "2nd": ["", "", "", ""],
            "PtWinner": [1, 2, 1, 1],
        }
    )


def test_compute_match_sq_structure_and_signs():
    m = _mini_match()
    out = sq.compute_match_sq(m, p1_serve=0.65, p1_return=0.40, best_of=3)
    for col in ("match_id", "Pt", "shot_index", "striker", "sq_point", "importance", "sq_match"):
        assert col in out.columns
    # Une ligne par coup décodé (6* = 1 ; 4f1b3f1@ = 4 ; 6f3* = 2 ; 4b2n@ = 2).
    assert len(out) == 1 + 4 + 2 + 2

    # Le coup terminal d'un point gagné par son frappeur a un SQ positif ;
    # une faute non-forcée du frappeur a un SQ négatif.
    ace = out[(out["Pt"] == 1)].iloc[-1]          # ace P1, frappeur=serveur gagnant
    assert ace["sq_match"] > 0
    err = out[(out["Pt"] == 2)].iloc[-1]          # P1 (serveur) commet la faute finale
    assert err["sq_match"] < 0


def test_compute_match_sq_telescopes_per_point():
    m = _mini_match()
    model = sq.RallyValueModel(min_samples=1).fit(m)
    out = sq.compute_match_sq(m, p1_serve=0.65, p1_return=0.40, model=model)
    for pt, grp in out.groupby("Pt"):
        row = m[m["Pt"] == pt].iloc[0]
        server_won = 1.0 if row["PtWinner"] == row["Svr"] else 0.0
        assert grp["sq_point"].sum() == pytest.approx(server_won - model.base)


# --- J9 : Shot_IQ (sélection d'action) -------------------------------------

def _value_events(n_wide_win, n_wide_loss, n_t_win, n_t_loss):
    rows = []
    rows += [{"match_id": "m", "ctx": "d", "direction": "wide", "striker_won": 1.0}] * n_wide_win
    rows += [{"match_id": "m", "ctx": "d", "direction": "wide", "striker_won": 0.0}] * n_wide_loss
    rows += [{"match_id": "m", "ctx": "d", "direction": "t", "striker_won": 1.0}] * n_t_win
    rows += [{"match_id": "m", "ctx": "d", "direction": "t", "striker_won": 0.0}] * n_t_loss
    return pd.DataFrame(rows)


_VOCAB = ("wide", "body", "t")


def test_policy_support_threshold_and_include():
    # Joueur qui ne joue QUE "wide".
    only_wide = pd.DataFrame({"match_id": ["m"] * 20, "ctx": ["d"] * 20, "direction": ["wide"] * 20})
    pop = pp.fit_population_policy(only_wide, ["ctx"], "direction", _VOCAB, alpha=2.0)
    pol = pp.fit_policy(only_wide, pop, alpha=2.0)
    sup = sq.policy_support(pol, ("d",), threshold=0.1)
    assert sup == ["wide"]
    # `include` force l'ajout de l'action choisie même hors support.
    sup2 = sq.policy_support(pol, ("d",), threshold=0.1, include="body")
    assert "body" in sup2 and "wide" in sup2


def test_shot_iq_zero_when_best_chosen_positive_otherwise():
    ev = _value_events(80, 20, 20, 80)        # V(wide) >> V(t)
    model = av.fit_action_value(ev, ["ctx"], "direction", _VOCAB, alpha=1.0, beta=1.0)
    mixed = pd.DataFrame({"match_id": ["m"] * 4, "ctx": ["d"] * 4, "direction": ["wide", "wide", "t", "t"]})
    pop = pp.fit_population_policy(mixed, ["ctx"], "direction", _VOCAB, alpha=2.0)
    pol = pp.fit_policy(mixed, pop, alpha=2.0)   # support = {wide, t}

    iq_best = sq.shot_iq_from_models(model, pol, ("d",), "wide", threshold=0.1)
    iq_sub = sq.shot_iq_from_models(model, pol, ("d",), "t", threshold=0.1)
    assert iq_best == pytest.approx(0.0)         # wide est le meilleur du support
    expected = model.value(("d",), "wide") - model.value(("d",), "t")
    assert iq_sub == pytest.approx(expected) and iq_sub > 0


def _shot_iq_population():
    rows = []
    for m in range(8):
        mid = f"m{m}"
        # Mix joue wide (gagnant) et t (perdant) : a un meilleur choix dans son répertoire.
        rows += [{"match_id": mid, "hitter": "Mix", "ctx": "d", "direction": "wide", "striker_won": 1.0}] * 3
        rows += [{"match_id": mid, "hitter": "Mix", "ctx": "d", "direction": "t", "striker_won": 0.0}] * 2
        # OnlyWide ne joue que wide (meilleure action) -> Shot_IQ nul.
        rows += [{"match_id": mid, "hitter": "OnlyWide", "ctx": "d", "direction": "wide", "striker_won": 1.0}] * 3
        # Ghost : aucune policy fournie -> non noté.
        rows += [{"match_id": mid, "hitter": "Ghost", "ctx": "d", "direction": "wide", "striker_won": 1.0}]
    return pd.DataFrame(rows)


def test_compute_shot_iq_nonnegative_and_discriminates():
    events = _shot_iq_population()
    pop = pp.fit_population_policy(events, ["ctx"], "direction", _VOCAB, alpha=2.0)
    policies = {
        "Mix": pp.fit_policy(events[events["hitter"] == "Mix"], pop, alpha=2.0),
        "OnlyWide": pp.fit_policy(events[events["hitter"] == "OnlyWide"], pop, alpha=2.0),
    }
    out = sq.compute_shot_iq(
        events, policies, ["ctx"], "direction", _VOCAB,
        value_alpha=1.0, value_beta=1.0, threshold=0.1, n_folds=4,
    )
    scored = out.dropna(subset=["shot_iq"])

    # Non-négatif partout ; Ghost (sans policy) non noté.
    assert (scored["shot_iq"] >= -1e-9).all()
    assert out[out["hitter"] == "Ghost"]["shot_iq"].isna().all()

    mix = scored[scored["hitter"] == "Mix"]["shot_iq"].mean()
    only = scored[scored["hitter"] == "OnlyWide"]["shot_iq"].mean()
    assert only == pytest.approx(0.0, abs=1e-9)   # toujours le meilleur choix
    assert mix > 0.1                              # paie ses choix sous-optimaux (t)


def test_compute_shot_iq_empty():
    empty = pd.DataFrame(columns=["match_id", "hitter", "ctx", "direction", "striker_won"])
    out = sq.compute_shot_iq(empty, {}, ["ctx"], "direction", _VOCAB)
    assert len(out) == 0 and "shot_iq" in out.columns


# --- J10 : décomposition VACC / SQ et pression -----------------------------

def test_add_decomposition_identity():
    scored = pd.DataFrame(
        {
            "striker_won": [1.0, 0.0, 1.0],
            "value_chosen": [0.60, 0.50, 0.55],
            "value_best": [0.70, 0.50, 0.65],
            "shot_iq": [0.10, 0.00, 0.10],   # = value_best - value_chosen
        }
    )
    out = sq.add_decomposition(scored)
    assert out["vacc"].tolist() == pytest.approx([0.40, -0.50, 0.45])
    assert out["sq"].tolist() == pytest.approx([0.30, -0.50, 0.35])
    # Identité exacte SQ = VACC - Shot_IQ.
    assert (out["sq"] - (out["vacc"] - out["shot_iq"])).abs().max() == pytest.approx(0.0)


def test_point_pressure_flags():
    points = pd.DataFrame(
        {
            "Set1": [0, 0, 0, 0],
            "Set2": [0, 0, 1, 0],
            "Gm1": [3, 3, 6, 5],
            "Gm2": [4, 1, 6, 4],
            "Pts": ["30-40", "30-15", "5-3", "40-AD"],
            "Svr": [1, 1, 1, 1],
            "TbSet": [0, 0, 1, 0],
        }
    )
    pr = sq.point_pressure(points)
    # 30-40 (serveur) = break point ; 30-15 = banal ; 5-3 en tie-break ; 40-AD = break point.
    assert list(pr["break_point"]) == [True, False, False, True]
    assert list(pr["is_tiebreak"]) == [False, False, True, False]
    assert list(pr["high_pressure"]) == [True, False, True, True]


def test_point_pressure_adds_importance_column():
    # J32 : point_importance s'ajoute EN PLUS ; les colonnes discrètes sont inchangées.
    points = pd.DataFrame(
        {
            "Set1": [0, 0, 0, 0],
            "Set2": [0, 0, 1, 0],
            "Gm1": [3, 3, 6, 5],
            "Gm2": [4, 1, 6, 4],
            "Pts": ["30-40", "30-15", "5-3", "40-AD"],
            "Svr": [1, 1, 1, 1],
            "TbSet": [0, 0, 1, 0],
        }
    )
    pr = sq.point_pressure(points)
    assert "point_importance" in pr.columns
    assert (pr["point_importance"] >= 0).all()
    # Non-régression : les drapeaux discrets restent identiques à avant l'ajout.
    assert list(pr["break_point"]) == [True, False, False, True]
    assert list(pr["is_tiebreak"]) == [False, False, True, False]
    assert list(pr["high_pressure"]) == [True, False, True, True]
    # Cohérence : I(s) moyen plus fort sous haute pression qu'en point banal.
    assert pr.loc[pr["high_pressure"], "point_importance"].mean() > \
        pr.loc[~pr["high_pressure"], "point_importance"].mean()
