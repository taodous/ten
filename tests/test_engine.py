"""Tests du moteur de matchup (`src/matchup/engine.py`, J12).

Construit des `PlayerModel` synthétiques et vérifie que le moteur surface les
bonnes zones d'exploitation / risques, chiffrées et triées par impact.
"""

import numpy as np
import pandas as pd
import pytest

from src.matchup import engine
from src.models.player_model import PlayerModel


def _model(player, serve_dirs, return_rates, pop_rates=None, pressure=None):
    """Construit un PlayerModel minimal pour le moteur (contexte deuce/2nd).

    Args:
        player: nom.
        serve_dirs: dict {direction: (freq, n)} pour le contexte deuce/2nd.
        return_rates: dict {direction: (win_rate, n)} de force de retour (2e service).
        pop_rates: dict {direction: (win_rate, n)} de retour de la POPULATION
            (2e service) ; défaut = `return_rates` (aucun effet structurel).
        pressure: liste de lignes pression optionnelle.
    """
    n_group = sum(n for _, n in serve_dirs.values())
    serve_profile = pd.DataFrame(
        [
            {"serve_side": "deuce", "serve_num": "2nd", "direction": d,
             "n": n, "n_group": n_group, "freq": freq}
            for d, (freq, n) in serve_dirs.items()
        ]
    )
    top = max(serve_dirs.items(), key=lambda kv: kv[1][0])
    serve_pred = pd.DataFrame(
        [{"serve_side": "deuce", "serve_num": "2nd", "entropy": 1.0,
          "top_direction": top[0], "top_prob": top[1][0]}]
    )
    return_value = pd.DataFrame(
        [{"serve_side": "deuce", "serve_num": "2nd", "direction": d, "n": n, "win_rate": wr}
         for d, (wr, n) in return_rates.items()]
    )
    return_value_pop = pd.DataFrame(
        [{"serve_side": "deuce", "serve_num": "2nd", "direction": d, "n": n, "win_rate": wr}
         for d, (wr, n) in (pop_rates or return_rates).items()]
    )
    pp_df = pd.DataFrame(
        pressure
        or [
            {"high_pressure": False, "n": 100, "shot_iq_cost": 0.01, "vacc": 0.03, "sq": 0.02},
            {"high_pressure": True, "n": 30, "shot_iq_cost": 0.02, "vacc": 0.00, "sq": -0.02},
        ]
    )
    return PlayerModel(
        player=player, n_serves=n_group, n_returns=int(return_value["n"].sum()),
        serve_profile=serve_profile, serve_policy=None, serve_predictability=serve_pred,
        serve_value=pd.DataFrame(columns=["serve_side", "serve_num", "direction", "n", "win_rate"]),
        return_value=return_value, return_value_pop=return_value_pop, pressure_profile=pp_df,
    )


def _x_and_y():
    # X/Y sur-performent sur le body AU-DELÀ de l'effet structurel de la population :
    # population body 0.45 / wide 0.35 (le body est mieux retourné par tous) ;
    # X body 0.50 / wide 0.30 -> avantage net body = (0.50-0.40) - (0.45-0.40) = +0.05.
    pop = {"body": (0.45, 1000), "wide": (0.35, 1000)}
    x = _model("X", serve_dirs={"body": (0.5, 60), "wide": (0.5, 60)},
               return_rates={"body": (0.50, 100), "wide": (0.30, 100)}, pop_rates=pop)
    y = _model("Y", serve_dirs={"body": (0.5, 60), "wide": (0.5, 60)},
               return_rates={"body": (0.55, 100), "wide": (0.35, 100)}, pop_rates=pop)
    return x, y


def _model_two_sides(player, serve_rows, return_rows, pop_rows):
    """PlayerModel couvrant plusieurs contextes (side × num) — pour tester l'anti-doublons.

    Args:
        player: nom.
        serve_rows: list de (side, num, direction, freq, n, n_group).
        return_rows: list de (side, num, direction, win_rate, n).
        pop_rows: list de (side, num, direction, win_rate, n).
    """
    serve_profile = pd.DataFrame(
        [{"serve_side": s, "serve_num": nu, "direction": d, "freq": f, "n": n, "n_group": ng}
         for (s, nu, d, f, n, ng) in serve_rows]
    )
    serve_pred = pd.DataFrame(
        [{"serve_side": s, "serve_num": nu, "entropy": 1.0, "top_direction": "body", "top_prob": 0.5}
         for (s, nu) in {(s, nu) for (s, nu, *_ ) in serve_rows}]
    )
    rv_cols = ["serve_side", "serve_num", "direction", "win_rate", "n"]
    return_value = pd.DataFrame(
        [{"serve_side": s, "serve_num": nu, "direction": d, "win_rate": wr, "n": n}
         for (s, nu, d, wr, n) in return_rows],
        columns=rv_cols,
    )
    return_value_pop = pd.DataFrame(
        [{"serve_side": s, "serve_num": nu, "direction": d, "win_rate": wr, "n": n}
         for (s, nu, d, wr, n) in pop_rows],
        columns=rv_cols,
    )
    pp_df = pd.DataFrame(
        [{"high_pressure": False, "n": 100, "shot_iq_cost": 0.01, "vacc": 0.03, "sq": 0.02},
         {"high_pressure": True, "n": 30, "shot_iq_cost": 0.02, "vacc": 0.00, "sq": -0.02}]
    )
    n_ret = int(return_value["n"].sum()) if len(return_value) else 0
    return PlayerModel(
        player=player, n_serves=int(serve_profile["n"].sum()), n_returns=n_ret,
        serve_profile=serve_profile, serve_policy=None, serve_predictability=serve_pred,
        serve_value=pd.DataFrame(columns=["serve_side", "serve_num", "direction", "n", "win_rate"]),
        return_value=return_value, return_value_pop=return_value_pop, pressure_profile=pp_df,
    )


def test_no_duplicated_return_cells_across_serve_sides():
    """J16 — deux contextes de service distincts ne doivent PAS partager une cellule
    de retour grossière (chiffres identiques). Échouait avec une clé (serve_num,
    direction) ; passe avec la clé complète (serve_side, serve_num, direction)."""
    # Y sert body des deux côtés en 2e service ; X retourne mieux le body côté deuce
    # (0.55) que côté ad (0.40). Population neutre (pas d'effet structurel).
    serve_rows = [
        ("deuce", "2nd", "body", 0.6, 60, 100), ("deuce", "2nd", "wide", 0.4, 40, 100),
        ("ad", "2nd", "body", 0.6, 60, 100), ("ad", "2nd", "wide", 0.4, 40, 100),
    ]
    y = _model_two_sides("Y", serve_rows, return_rows=[], pop_rows=[])  # Y ne retourne pas ici
    x_return = [
        ("deuce", "2nd", "body", 0.55, 100), ("deuce", "2nd", "wide", 0.45, 100),
        ("ad", "2nd", "body", 0.40, 100), ("ad", "2nd", "wide", 0.50, 100),
    ]
    x_pop = [
        ("deuce", "2nd", "body", 0.50, 1000), ("deuce", "2nd", "wide", 0.50, 1000),
        ("ad", "2nd", "body", 0.50, 1000), ("ad", "2nd", "wide", 0.50, 1000),
    ]
    x = _model_two_sides("X", serve_rows, return_rows=x_return, pop_rows=x_pop)

    ex = engine.find_exploitation_zones(x, y, min_serve=20, min_return=20, min_freq=0.15)
    body = ex[ex["serve_direction"] == "body"]
    # Deux assertions body (deuce + ad), avec des taux de retour DISTINCTS.
    assert set(body["context"]) == {"deuce/2nd", "ad/2nd"}
    rates = body.set_index("context")["return_win_rate"]
    assert rates["deuce/2nd"] == pytest.approx(0.55)
    assert rates["ad/2nd"] == pytest.approx(0.40)
    assert rates["deuce/2nd"] != rates["ad/2nd"]
    # Aucune paire d'assertions n'est un doublon (mêmes return_win_rate, edge, n_return).
    keys = list(zip(ex["return_win_rate"].round(9), ex["edge"].round(9), ex["n_return"]))
    assert len(keys) == len(set(keys))


def test_returner_baseline_weighted():
    x, _ = _x_and_y()
    # (0.50*100 + 0.30*100) / 200 = 0.40.
    assert engine._returner_baseline(x) == pytest.approx(0.40)


def test_structural_body_advantage_not_surfaced():
    """Le corps mieux retourné par TOUT LE MONDE ne doit PAS remonter (artefact).

    Avant J39 (ratios bruts), le dé-biais était une soustraction exacte : un
    joueur reproduisant la population donnait `edge == 0` pile. J39 (mode "self")
    régularisait chaque camp vers SES propres moyennes, ce qui laissait un petit
    résidu (±quelques dixièmes de point). J40 (mode "pop", défaut) ancre le
    JOUEUR vers la POPULATION et traite celle-ci comme référence fixe : un motif
    purement structurel (joueur = population) redonne `edge == 0` EXACTEMENT, la
    garantie algébrique de J16 est restaurée SANS perdre la réduction de variance
    (ADR-007 §1, docs/EDGE_RELIABILITY.md §2)."""
    pop = {"body": (0.50, 1000), "wide": (0.30, 1000)}
    x = _model("X", serve_dirs={"body": (0.5, 60), "wide": (0.5, 60)},
               return_rates={"body": (0.50, 100), "wide": (0.30, 100)}, pop_rates=pop)
    y = _model("Y", serve_dirs={"body": (0.5, 60), "wide": (0.5, 60)},
               return_rates={"body": (0.50, 100), "wide": (0.30, 100)}, pop_rates=pop)
    mu = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15)
    # Dé-biais EXACT (J40) : joueur = population -> edge nul pile sur chaque direction.
    assert (mu.exploit["edge"].abs() < 1e-9).all()
    # AUCUN motif structurel n'est déclaré significatif : le garde-fou tient.
    assert (~mu.exploit["edge_significant"]).all()


def test_pop_mode_cancels_structural_exactly_where_self_leaves_residual():
    """J40 — le mode "pop" annule EXACTEMENT un motif structurel, "self" non.

    Sur un joueur reproduisant la population (cellule plus petite que la
    population), le mode "self" (J39) laisse un résidu non nul des deux signes,
    tandis que le mode "pop" (J40) redonne edge=0 pile — c'est la garantie J16
    restaurée. Les deux restent NON significatifs (garde-fou intact)."""
    pop = {"body": (0.60, 5000), "wide": (0.40, 5000), "t": (0.50, 5000)}
    ret = {"body": (0.60, 100), "wide": (0.40, 100), "t": (0.50, 100)}
    x = _model("X", serve_dirs={"body": (0.4, 80), "wide": (0.3, 60), "t": (0.3, 60)},
               return_rates=ret, pop_rates=pop)
    y = _model("Y", serve_dirs={"body": (0.4, 80), "wide": (0.3, 60), "t": (0.3, 60)},
               return_rates=ret, pop_rates=pop)
    mu_self = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15,
                                   shrink_mode="self")
    mu_pop = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15,
                                  shrink_mode="pop")
    assert (mu_pop.exploit["edge"].abs() < 1e-9).all()          # J40 : exact
    assert (mu_self.exploit["edge"].abs() > 1e-6).any()         # J39 : résidu non nul
    assert (~mu_pop.exploit["edge_significant"]).all()          # garde-fou intact
    assert (~mu_self.exploit["edge_significant"]).all()


def test_exploit_surfaces_attackable_direction():
    x, y = _x_and_y()
    mu = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15)
    top = mu.exploit.iloc[0]
    # Y sert body souvent et X le punit (edge > 0) -> 1re opportunité.
    assert top["serve_direction"] == "body"
    assert top["edge"] > 0 and top["impact"] > 0
    assert top["n_serve"] > 0 and top["n_return"] > 0
    # La direction wide (edge négatif) n'est pas une opportunité.
    wide = mu.exploit[mu.exploit["serve_direction"] == "wide"].iloc[0]
    assert wide["impact"] < 0


def test_risks_surface_x_weakness():
    x, y = _x_and_y()
    mu = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15)
    top = mu.risks.iloc[0]
    # X sert body et Y le punit -> risque principal.
    assert top["server"] == "X" and top["returner"] == "Y"
    assert top["serve_direction"] == "body" and top["edge"] > 0


def test_min_freq_and_min_return_filters():
    # Direction rare (freq 0.05) ignorée ; retour sous-échantillonné ignoré.
    y = _model("Y", serve_dirs={"body": (0.05, 5), "wide": (0.95, 95)},
               return_rates={"body": (0.50, 5), "wide": (0.40, 100)})
    x, _ = _x_and_y()
    ex = engine.find_exploitation_zones(x, y, min_serve=20, min_return=20, min_freq=0.15)
    # body : freq trop basse ; et n_return (5) < min -> exclu. wide reste possible.
    assert "body" not in set(ex["serve_direction"])


def test_pressure_fragility():
    x, y = _x_and_y()
    mu = engine.build_matchup(x, y)
    frag = mu.x_pressure
    # sq_drop = sq_normal - sq_pressure = 0.02 - (-0.02) = 0.04.
    assert frag["sq_drop"] == pytest.approx(0.04)
    assert frag["n_pressure"] == 30


def test_results_sorted_by_impact():
    x, y = _x_and_y()
    ex = engine.find_exploitation_zones(x, y)
    assert list(ex["impact"]) == sorted(ex["impact"], reverse=True)


# --- J23 : moteur generalise (echange) + seuil plancher ---------------------

def _add_rally(model, profile_rows, defense_rows, pop_rows):
    """Greffe les tables d'echange (J23) sur un PlayerModel de test."""
    model.rally_profile = pd.DataFrame(
        profile_rows, columns=["off_def_band", "direction", "n", "n_group", "freq"]
    )
    cols = ["off_def_band", "direction", "n", "win_rate"]
    model.rally_defense = pd.DataFrame(defense_rows, columns=cols)
    model.rally_defense_pop = pd.DataFrame(pop_rows, columns=cols)
    return model


def test_rally_confrontation_sourced_dedup_and_floor():
    x, y = _x_and_y()
    # Y attaque depuis la bande "neutre" : 3 directions ~ equifrequentes.
    yprof = [
        {"off_def_band": "neutre", "direction": "fh_side", "n": 34, "n_group": 100, "freq": 0.34},
        {"off_def_band": "neutre", "direction": "middle", "n": 33, "n_group": 100, "freq": 0.33},
        {"off_def_band": "neutre", "direction": "bh_side", "n": 33, "n_group": 100, "freq": 0.33},
    ]
    _add_rally(y, yprof, [], [])
    # Defense de X : fort vs fh (mais peu de donnees), vs middle (bcp), faible vs bh.
    xdef = [
        {"off_def_band": "neutre", "direction": "fh_side", "n": 15, "win_rate": 0.60},   # < plancher
        {"off_def_band": "neutre", "direction": "middle", "n": 120, "win_rate": 0.55},   # affichable
        {"off_def_band": "neutre", "direction": "bh_side", "n": 120, "win_rate": 0.45},
    ]
    xpop = [
        {"off_def_band": "neutre", "direction": d, "n": 1000, "win_rate": 0.50}
        for d in ("fh_side", "middle", "bh_side")
    ]
    _add_rally(x, [], xdef, xpop)

    mu = engine.build_matchup(x, y, min_rally=10, min_freq=0.15, floor=30)
    er = mu.exploit_rally
    assert len(er) == 3
    # Assertions chiffrees + sourcees en n.
    for col in ("context", "direction", "edge", "impact", "n_action", "n_value", "below_floor"):
        assert col in er.columns
    assert (er["n_value"] > 0).all() and (er["n_action"] > 0).all()
    # Zero doublon (contexte, direction).
    keys = list(zip(er["context"], er["direction"]))
    assert len(keys) == len(set(keys))
    # fh : edge > 0 MAIS sous plancher -> marquee, non affichee.
    fh = er[er["direction"] == "fh_side"].iloc[0]
    assert fh["edge"] > 0 and bool(fh["below_floor"]) is True
    # L'affichable ne contient que des assertions au-dessus du plancher, edge > 0.
    disp = engine.displayable(er)
    assert set(disp["direction"]) == {"middle"}
    assert (disp["n_value"] >= 30).all() and (~disp["below_floor"]).all()
    assert (disp["edge"] > 0).all()


# --- J34 : wilson_interval + IC sur les assertions ---------------------------

def test_wilson_interval_contains_point_estimate_and_bounded():
    lo, hi = engine.wilson_interval(55, 100)
    assert 0.0 <= lo <= 0.55 <= hi <= 1.0


def test_wilson_interval_narrows_as_n_grows():
    # Même proportion (50%), n croissant -> intervalle plus étroit (J34, critère).
    lo10, hi10 = engine.wilson_interval(5, 10)
    lo100, hi100 = engine.wilson_interval(50, 100)
    lo1000, hi1000 = engine.wilson_interval(500, 1000)
    width10, width100, width1000 = hi10 - lo10, hi100 - lo100, hi1000 - lo1000
    assert width10 > width100 > width1000


def test_wilson_interval_higher_confidence_is_wider():
    lo90, hi90 = engine.wilson_interval(50, 100, confidence=0.90)
    lo99, hi99 = engine.wilson_interval(50, 100, confidence=0.99)
    assert (hi99 - lo99) > (hi90 - lo90)


def test_wilson_interval_edge_cases():
    assert all(np.isnan(v) for v in engine.wilson_interval(0, 0))
    lo, hi = engine.wilson_interval(0, 20)
    assert lo == pytest.approx(0.0) and hi > 0.0
    lo, hi = engine.wilson_interval(20, 20)
    assert hi == pytest.approx(1.0) and lo < 1.0


def test_confront_axis_exposes_wilson_ci_columns():
    x, y = _x_and_y()
    mu = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15)
    for col in (
        "return_win_rate_lo", "return_win_rate_hi",
        "return_baseline_lo", "return_baseline_hi",
    ):
        assert col in mu.exploit.columns
    top = mu.exploit.iloc[0]
    # L'IC encadre bien l'estimation ponctuelle.
    assert top["return_win_rate_lo"] <= top["return_win_rate"] <= top["return_win_rate_hi"]
    assert top["return_baseline_lo"] <= top["return_baseline"] <= top["return_baseline_hi"]


def test_confront_ci_narrows_with_larger_sample():
    # find_exploitation_zones(model_x, model_y) confronte le SERVICE de Y au RETOUR
    # de X (Y prévisible, X fort en retour) -> c'est le retour de X (returner) qui
    # porte n_return. Même win_rate (55%), effectif de retour x10 -> IC plus étroit.
    y = _model("Y", serve_dirs={"body": (0.5, 60), "wide": (0.5, 60)},
               return_rates={"body": (0.40, 100), "wide": (0.40, 100)})
    x_small = _model("X", serve_dirs={"body": (0.5, 60), "wide": (0.5, 60)},
                      return_rates={"body": (0.55, 30), "wide": (0.35, 30)})
    x_large = _model("X", serve_dirs={"body": (0.5, 60), "wide": (0.5, 60)},
                      return_rates={"body": (0.55, 300), "wide": (0.35, 300)})
    ex_small = engine.find_exploitation_zones(x_small, y, min_serve=20, min_return=20, min_freq=0.15)
    ex_large = engine.find_exploitation_zones(x_large, y, min_serve=20, min_return=20, min_freq=0.15)
    row_small = ex_small[ex_small["serve_direction"] == "body"].iloc[0]
    row_large = ex_large[ex_large["serve_direction"] == "body"].iloc[0]
    width_small = row_small["return_win_rate_hi"] - row_small["return_win_rate_lo"]
    width_large = row_large["return_win_rate_hi"] - row_large["return_win_rate_lo"]
    assert width_large < width_small


def test_build_matchup_confidence_propagates_to_wider_interval():
    x, y = _x_and_y()
    mu90 = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15, confidence=0.90)
    mu99 = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15, confidence=0.99)
    assert mu90.confidence == pytest.approx(0.90)
    assert mu99.confidence == pytest.approx(0.99)
    top90 = mu90.exploit.iloc[0]
    top99 = mu99.exploit.iloc[0]
    width90 = top90["return_win_rate_hi"] - top90["return_win_rate_lo"]
    width99 = top99["return_win_rate_hi"] - top99["return_win_rate_lo"]
    assert width99 > width90


# --- J35 : bootstrap_edge_ci + significativité des edges ---------------------

def test_bootstrap_edge_ci_contains_zero_for_weak_edge_small_sample():
    # Edge modeste (5 pts), petits effectifs -> l'IC bootstrap doit contenir 0
    # (l'avantage n'est pas distinguable du bruit d'échantillonnage).
    lo, hi = engine.bootstrap_edge_ci(
        win=0.50, n_value=100, base=0.40, base_n=200,
        pop_win=0.45, pop_n=1000, pop_base=0.40, pop_base_n=1000,
    )
    assert lo < 0.0 < hi


def test_bootstrap_edge_ci_excludes_zero_for_strong_edge_large_sample():
    # Edge net (15 pts) sur de gros effectifs -> l'IC bootstrap doit exclure 0.
    lo, hi = engine.bootstrap_edge_ci(
        win=0.65, n_value=5000, base=0.40, base_n=5000,
        pop_win=0.40, pop_n=5000, pop_base=0.40, pop_base_n=5000,
    )
    assert lo > 0.0


def test_bootstrap_edge_ci_narrows_with_larger_sample():
    lo_small, hi_small = engine.bootstrap_edge_ci(
        win=0.55, n_value=50, base=0.40, base_n=50,
        pop_win=0.40, pop_n=50, pop_base=0.40, pop_base_n=50,
    )
    lo_large, hi_large = engine.bootstrap_edge_ci(
        win=0.55, n_value=2000, base=0.40, base_n=2000,
        pop_win=0.40, pop_n=2000, pop_base=0.40, pop_base_n=2000,
    )
    assert (hi_large - lo_large) < (hi_small - lo_small)


def test_bootstrap_edge_ci_deterministic_with_fixed_seed():
    kwargs = dict(win=0.55, n_value=100, base=0.40, base_n=100,
                  pop_win=0.40, pop_n=100, pop_base=0.40, pop_base_n=100)
    a = engine.bootstrap_edge_ci(**kwargs, seed=7)
    b = engine.bootstrap_edge_ci(**kwargs, seed=7)
    c = engine.bootstrap_edge_ci(**kwargs, seed=8)
    assert a == b
    assert a != c


def test_bootstrap_edge_ci_nan_when_missing_data():
    lo, hi = engine.bootstrap_edge_ci(
        win=float("nan"), n_value=0, base=0.4, base_n=0,
        pop_win=0.4, pop_n=0, pop_base=0.4, pop_base_n=0,
    )
    assert np.isnan(lo) and np.isnan(hi)


def test_confront_axis_exposes_bootstrap_edge_columns_and_significance():
    x, y = _x_and_y()
    mu = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15)
    for col in ("edge_lo", "edge_hi", "edge_significant"):
        assert col in mu.exploit.columns
    top = mu.exploit.iloc[0]
    assert top["edge_lo"] <= top["edge"] <= top["edge_hi"]
    assert isinstance(bool(top["edge_significant"]), bool)
    # Cohérence interne : significatif ssi l'IC exclut 0.
    for r in mu.exploit.itertuples():
        if pd.isna(r.edge_lo) or pd.isna(r.edge_hi):
            assert not r.edge_significant
        else:
            assert bool(r.edge_significant) == (r.edge_lo > 0 or r.edge_hi < 0)


# --- J36 : le plancher DEFAULT_FLOOR est dérivé d'une marge ciblée -----------

def test_default_floor_bounds_wilson_half_width_to_target_margin():
    # ADR-005 §3 : n>=DEFAULT_FLOOR garantit une demi-largeur d'IC de Wilson
    # d'au plus ~15 pts à 90% de confiance sur la plage de win_rate observee
    # (0.30-0.70). Ce test regarde le calcul en garde-fou de regression : si la
    # marge documentee derive (constante changee sans mise a jour de l'ADR), il
    # doit echouer.
    n = engine.DEFAULT_FLOOR
    for p in (0.30, 0.40, 0.50, 0.60, 0.70):
        k = round(p * n)
        lo, hi = engine.wilson_interval(k, n, confidence=0.90)
        half_width_pts = 100 * (hi - lo) / 2
        assert half_width_pts <= 15.0


def test_default_floor_is_the_minimal_n_meeting_the_margin_at_worst_case():
    # Le pire cas (p=0.5) doit repasser sous le seuil cible a n=DEFAULT_FLOOR
    # mais pas au palier immediatement inferieur (n-10) : le plancher n'est pas
    # choisi plus haut que necessaire.
    n = engine.DEFAULT_FLOOR

    def half_width(k_n, p=0.5):
        k = round(p * k_n)
        lo, hi = engine.wilson_interval(k, k_n, confidence=0.90)
        return 100 * (hi - lo) / 2

    assert half_width(n) <= 15.0
    assert half_width(n - 10) > 15.0


# --- J39 : shrinkage de `edge` avant bootstrap (ADR-007 §1) ------------------

def test_bootstrap_edge_ci_shrink_narrows_ci_vs_raw():
    # Cellule `win` petite (n=30, variance dominante) : régulariser vers l'ancre
    # de contexte doit RESSERRER l'IC de `edge` par rapport aux ratios bruts
    # (Var passe de p(1-p)/n à n·p(1-p)/(n+alpha)²).
    kw = dict(win=0.70, n_value=30, base=0.50, base_n=2000,
              pop_win=0.50, pop_n=50000, pop_base=0.50, pop_base_n=50000)
    lo_raw, hi_raw = engine.bootstrap_edge_ci(**kw)
    shrink = engine._EdgeShrinkage(
        alpha=20.0, beta=50.0, win_anchor=0.50, base_anchor=0.50,
        pop_win_anchor=0.50, pop_base_anchor=0.50,
    )
    lo_s, hi_s = engine.bootstrap_edge_ci(**kw, shrink=shrink)
    assert (hi_s - lo_s) < (hi_raw - lo_raw)


def test_bootstrap_edge_ci_shrink_pulls_edge_toward_zero():
    # Le shrinkage tire chaque proportion vers son ancre -> le centre de l'Ice de
    # `edge` se rapproche de 0 (biais assumé, ADR-007 §1) : ici win=0.70 sur-jouée
    # sur peu de données, ancres à 0.50.
    kw = dict(win=0.70, n_value=30, base=0.50, base_n=2000,
              pop_win=0.50, pop_n=50000, pop_base=0.50, pop_base_n=50000)
    lo_raw, hi_raw = engine.bootstrap_edge_ci(**kw)
    shrink = engine._EdgeShrinkage(
        alpha=20.0, beta=50.0, win_anchor=0.50, base_anchor=0.50,
        pop_win_anchor=0.50, pop_base_anchor=0.50,
    )
    lo_s, hi_s = engine.bootstrap_edge_ci(**kw, shrink=shrink)
    assert abs((lo_s + hi_s) / 2) < abs((lo_raw + hi_raw) / 2)


def test_confront_axis_uses_shrunk_edge_smaller_than_raw_did():
    # Sur _x_and_y, la diff-in-diff BRUTE du body vaut (0.50-0.40)-(0.45-0.40)=0.05 ;
    # l'edge régularisé reste positif (avantage réel préservé) mais est tiré vers 0.
    x, y = _x_and_y()
    mu = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15)
    body = mu.exploit[mu.exploit["serve_direction"] == "body"].iloc[0]
    assert 0.0 < body["edge"] < 0.05
    # L'affichage reste le ratio BRUT (J38 non touché) : X retourne le body à 50%.
    assert body["return_win_rate"] == pytest.approx(0.50)


def test_edge_significant_implies_nonzero_and_coherent_sign():
    # Non-régression J39 : un edge déclaré significatif est non nul, de signe
    # cohérent avec le côté de son IC bootstrap, et correspond à une vraie
    # sur-performance défensive (win > base).
    pop = {"body": (0.45, 5000), "wide": (0.35, 5000)}
    x = _model("X", serve_dirs={"body": (0.5, 300), "wide": (0.5, 300)},
               return_rates={"body": (0.62, 800), "wide": (0.30, 800)}, pop_rates=pop)
    y = _model("Y", serve_dirs={"body": (0.5, 300), "wide": (0.5, 300)},
               return_rates={"body": (0.62, 800), "wide": (0.30, 800)}, pop_rates=pop)
    mu = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15)
    sig = mu.exploit[mu.exploit["edge_significant"]]
    assert len(sig) >= 1                      # au moins un edge significatif construit
    for r in sig.itertuples():
        assert r.edge != 0.0
        assert (r.edge > 0) == (r.edge_lo > 0)          # signe cohérent avec l'IC
        if r.edge > 0:
            assert r.return_win_rate > r.return_baseline  # cohérent avec win > base
