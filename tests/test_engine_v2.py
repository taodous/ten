"""Tests du moteur V2 (`src/matchup/engine_v2.py`).

J44 — étape A (diagnostic absolu) : sur des décisions synthétiques, les failles
remontées correspondent aux contextes DÉLIBÉRÉMENT sous-optimaux, sans référence à
un adversaire ; anti-fuite, plancher/repli, deux axes.

J45 — étape B (croisement faille × force) : `_attach_gap` compose `impact_v2 =
gap* × edge`, qualifie `two_stage_robust`, et NE réduit PAS les constats robustes de
la V1 (`edge_significant` propagé) ; `confront_two_stage` de bout en bout.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.matchup import engine
from src.matchup import engine_v2 as e2
from src.models import action_value as av
from src.models import ideal_player as ip
from src.models import player_policy as pp
from src.models.player_model import PlayerModel


# --------------------------------------------------------------------------
# Fabriques de décisions synthétiques
# --------------------------------------------------------------------------

def _serve_rows(match_id, hitter, side, num, direction, wins, losses):
    """Décisions de service (avec issue), `wins` gagnées + `losses` perdues."""
    rows = [{"match_id": match_id, "hitter": hitter, "serve_side": side,
             "serve_num": num, "direction": direction, "striker_won": 1.0}
            for _ in range(wins)]
    rows += [{"match_id": match_id, "hitter": hitter, "serve_side": side,
              "serve_num": num, "direction": direction, "striker_won": 0.0}
             for _ in range(losses)]
    return rows


def _serve_pool(player="Yy"):
    """Pool de service : population `Z` (wide bon, t mauvais) + joueur `Yy`.

    Dans les deux contextes (deuce/1st et ad/1st), `wide` gagne ~80 %, `t` ~20 %.
    `Yy` joue MAL en deuce (t, la mauvaise direction) et BIEN en ad (wide).
    Anti-fuite : `Yy` GAGNE tous ses services `t` — s'ils entraient dans la valeur,
    le gap deuce s'effondrerait ; ils ne doivent PAS l'entamer (matchs de Yy exclus).
    """
    rows = []
    for m in ("z0", "z1", "z2", "z3"):
        for side in ("d", "ad"):
            rows += _serve_rows(m, "Z", side, "1st", "wide", 40, 10)
            rows += _serve_rows(m, "Z", side, "1st", "t", 10, 40)
    # Joueur : deuce -> t (mauvais) mais GAGNE tout ; ad -> wide (bon).
    rows += _serve_rows("y0", player, "d", "1st", "t", 40, 0)
    rows += _serve_rows("y0", player, "ad", "1st", "wide", 40, 0)
    df = pd.DataFrame(rows)
    df["Pt"] = range(len(df))
    return df


def _rally_rows(match_id, hitter, band, direction, wins, losses):
    """Décisions d'échange (contexte enrichi J19) avec issue."""
    base = {"match_id": match_id, "hitter": hitter, "shot_type": "forehand",
            "off_def_band": band, "game_phase": "rally", "importance": "low",
            "direction": direction}
    rows = [{**base, "striker_won": 1.0} for _ in range(wins)]
    rows += [{**base, "striker_won": 0.0} for _ in range(losses)]
    return rows


def _rally_pool(player="Yy"):
    """Pool d'échange : `fh_side` bon, `bh_side` mauvais ; `Yy` joue `bh_side`."""
    rows = []
    for m in ("z0", "z1", "z2", "z3"):
        rows += _rally_rows(m, "Z", "neutre", "fh_side", 35, 15)
        rows += _rally_rows(m, "Z", "neutre", "bh_side", 15, 35)
    rows += _rally_rows("y0", player, "neutre", "bh_side", 40, 0)   # mauvais choix, gagne tout
    df = pd.DataFrame(rows)
    df["Pt"] = range(len(df))
    return df


def _serve_ideal(pool):
    value = av.fit_action_value(pool, e2.SERVE_CONTEXT, "direction", pp.SERVE_DIR_VOCAB)
    return ip.build_ideal_policy(value, pool)


def _rally_ideal(pool):
    value = av.fit_action_value(pool, av.RALLY_CONTEXT, "direction", pp.RALLY_DIR_VOCAB)
    return ip.build_ideal_policy(value, pool)


# --------------------------------------------------------------------------
# _diagnose_axis — service
# --------------------------------------------------------------------------

def test_serve_surfaces_deliberate_weakness_on_top():
    pool = _serve_pool()
    ideal = _serve_ideal(pool)
    out = e2._diagnose_axis("Yy", pool, ideal, "serve")
    assert list(out.columns) == e2._DIAGNOSE_COLS
    # La faille délibérée (deuce/1st, joue t) domine ; ad/1st (joue wide) est
    # bien mieux joué. NB : `aggregate_gaps` lisse le point d'estimation entre
    # contextes (J42), donc ad n'est pas exactement 0 — mais reste NON robuste
    # (IC brut = 0) et loin derrière la vraie faille.
    top = out.iloc[0]
    assert top["context"] == "d/1st"
    assert top["gap"] > 0.1
    good = out[out["context"] == "ad/1st"].iloc[0]
    assert not good["robust"]
    assert top["gap"] > good["gap"]


def test_serve_weakness_is_robust_and_sourced():
    pool = _serve_pool()
    out = e2._diagnose_axis("Yy", pool, _serve_ideal(pool), "serve")
    top = out[out["context"] == "d/1st"].iloc[0]
    assert top["n"] == 40 and not top["below_floor"]
    assert top["robust"] and top["status"] == "robuste"
    assert top["gap_lo"] > 0.0            # IC exclut 0


def test_serve_anti_leak_excludes_player_matches():
    # `Yy` gagne TOUS ses services `t` (mauvaise direction). Si la valeur incluait
    # ses matchs, `t` paraîtrait excellent et le gap deuce s'effondrerait. Exclus,
    # le gap reste grand -> preuve que la valeur est estimée hors des matchs de Yy.
    pool = _serve_pool()
    out = e2._diagnose_axis("Yy", pool, _serve_ideal(pool), "serve")
    top = out[out["context"] == "d/1st"].iloc[0]
    assert top["gap"] > 0.2


# --------------------------------------------------------------------------
# _diagnose_axis — échange
# --------------------------------------------------------------------------

def test_rally_surfaces_deliberate_weakness():
    pool = _rally_pool()
    out = e2._diagnose_axis("Yy", pool, _rally_ideal(pool), "rally")
    assert list(out.columns) == e2._DIAGNOSE_COLS
    row = out.iloc[0]
    assert row["axis"] == "rally" and row["context"] == "neutre"
    assert row["gap"] > 0.1 and row["robust"]


# --------------------------------------------------------------------------
# Plancher / repli hiérarchique
# --------------------------------------------------------------------------

def test_sparse_context_below_floor_not_robust():
    # Joueur avec seulement 5 services en deuce (< plancher 30) : marqué below_floor,
    # jamais robuste, et le repli descend d'un niveau (context_level != "complet").
    pool = _serve_pool()
    pool = pool[pool["hitter"] == "Z"].copy()            # garde la population dense
    sparse = pd.DataFrame(_serve_rows("y0", "Yy", "d", "1st", "t", 5, 0))
    sparse["Pt"] = range(len(sparse))
    decisions = pd.concat([pool, sparse], ignore_index=True)
    out = e2._diagnose_axis("Yy", decisions, _serve_ideal(decisions), "serve", floor=30)
    row = out[out["context"] == "d/1st"].iloc[0]
    assert row["n"] == 5 and row["below_floor"] and not row["robust"]
    assert row["context_level"] != "complet"


# --------------------------------------------------------------------------
# diagnose_absolute — bout-en-bout, deux axes, SANS adversaire
# --------------------------------------------------------------------------

def test_diagnose_absolute_combines_axes_without_opponent():
    serve_pool = _serve_pool()
    rally_pool = _rally_pool()
    ideal_refs = e2.IdealReferences(
        serve_ideal=_serve_ideal(serve_pool),
        rally_ideal=_rally_ideal(rally_pool),
        rally_decisions=rally_pool,
    )
    references = SimpleNamespace(serve_decisions=serve_pool)
    model_y = SimpleNamespace(player="Yy")               # aucun modèle X requis

    out = e2.diagnose_absolute(model_y, ideal_refs, references)
    assert list(out.columns) == e2._DIAGNOSE_COLS
    assert set(out["axis"]) == {"serve", "rally"}        # les deux axes présents
    # Trié par gap décroissant : la faille la plus coûteuse est en tête.
    assert out["gap"].is_monotonic_decreasing
    # Les deux failles délibérées (service deuce/t, échange bh_side) sont robustes.
    assert out[out["robust"]]["gap"].min() > 0.1


def test_diagnose_absolute_empty_for_unknown_player():
    serve_pool = _serve_pool()
    rally_pool = _rally_pool()
    ideal_refs = e2.IdealReferences(
        serve_ideal=_serve_ideal(serve_pool),
        rally_ideal=_rally_ideal(rally_pool),
        rally_decisions=rally_pool,
    )
    references = SimpleNamespace(serve_decisions=serve_pool)
    out = e2.diagnose_absolute(SimpleNamespace(player="Nobody"), ideal_refs, references)
    assert len(out) == 0 and list(out.columns) == e2._DIAGNOSE_COLS


# ==========================================================================
# J45 — étape B : croisement faille × force
# ==========================================================================

def _assertions(rows):
    """Assertions V1 minimales (une par contexte × direction)."""
    return pd.DataFrame(
        rows, columns=["context", "direction", "edge", "edge_significant", "below_floor"]
    )


def _failles(rows):
    """Sortie `diagnose_absolute` minimale (context, axis, gap, robust)."""
    return pd.DataFrame(rows, columns=["axis", "context", "gap", "robust"])


def test_attach_gap_composes_impact_and_qualifies():
    assertions = _assertions([
        ("d/1st", "wide", 0.06, True, False),    # X fort ; Y décide mal ici -> levier
        ("ad/1st", "t", 0.05, True, False),      # X fort MAIS Y décide déjà bien -> pas un levier
    ])
    failles = _failles([
        ("serve", "d/1st", 0.30, True),          # faille robuste de Y
        ("serve", "ad/1st", 0.00, False),        # aucun gap
    ])
    out = e2._attach_gap(assertions, failles, "serve")
    assert list(out.columns[-4:]) == e2._TWO_STAGE_COLS
    d = out[out["context"] == "d/1st"].iloc[0]
    ad = out[out["context"] == "ad/1st"].iloc[0]
    # impact_v2 = gap* x edge.
    assert d["impact_v2"] == pytest.approx(0.30 * 0.06)
    assert ad["impact_v2"] == pytest.approx(0.00 * 0.05)
    # two_stage_robust exige les DEUX (edge significatif ET gap* robuste).
    assert d["two_stage_robust"] and not ad["two_stage_robust"]
    # Trié par impact_v2 décroissant : le vrai levier passe devant.
    assert out.iloc[0]["context"] == "d/1st"


def test_attach_gap_missing_context_is_not_exploitable():
    assertions = _assertions([("d/2nd", "body", 0.08, True, False)])
    failles = _failles([("serve", "d/1st", 0.30, True)])   # pas de gap pour d/2nd
    out = e2._attach_gap(assertions, failles, "serve")
    row = out.iloc[0]
    assert np.isnan(row["gap_star"]) and not row["gap_robust"]
    assert row["impact_v2"] == 0.0 and not row["two_stage_robust"]


def test_attach_gap_empty_assertions():
    out = e2._attach_gap(_assertions([]), _failles([("serve", "d/1st", 0.3, True)]), "serve")
    assert len(out) == 0
    assert all(c in out.columns for c in e2._TWO_STAGE_COLS)


# --- confront_two_stage bout-en-bout (modèles + décisions cohérents) --------

def _serve_rows_ctx(match_id, hitter, direction, wins, losses):
    """Décisions de service en contexte deuce/2nd (aligné sur les PlayerModel du test)."""
    return _serve_rows(match_id, hitter, "deuce", "2nd", direction, wins, losses)


def _serve_pool_xyz():
    """Pool deuce/2nd : population Z (wide bon, body mauvais) + Xx (wide) + Yy (body)."""
    rows = []
    for m in ("z0", "z1", "z2", "z3"):
        rows += _serve_rows_ctx(m, "Z", "wide", 35, 15)
        rows += _serve_rows_ctx(m, "Z", "body", 15, 35)
    rows += _serve_rows_ctx("y0", "Yy", "body", 40, 0)   # Y décide mal (body faible)
    rows += _serve_rows_ctx("x0", "Xx", "wide", 40, 0)   # X décide bien (wide fort)
    df = pd.DataFrame(rows)
    df["Pt"] = range(len(df))
    return df


def _pm(player, serve_dirs, return_rates, pop_rates):
    """PlayerModel minimal en contexte deuce/2nd (miroir de test_engine._model)."""
    n_group = sum(n for _, n in serve_dirs.values())
    serve_profile = pd.DataFrame(
        [{"serve_side": "deuce", "serve_num": "2nd", "direction": d,
          "n": n, "n_group": n_group, "freq": f} for d, (f, n) in serve_dirs.items()]
    )
    serve_pred = pd.DataFrame(
        [{"serve_side": "deuce", "serve_num": "2nd", "entropy": 1.0,
          "top_direction": "body", "top_prob": 0.5}]
    )
    return_value = pd.DataFrame(
        [{"serve_side": "deuce", "serve_num": "2nd", "direction": d, "n": n, "win_rate": wr}
         for d, (wr, n) in return_rates.items()]
    )
    return_value_pop = pd.DataFrame(
        [{"serve_side": "deuce", "serve_num": "2nd", "direction": d, "n": n, "win_rate": wr}
         for d, (wr, n) in pop_rates.items()]
    )
    pp_df = pd.DataFrame([
        {"high_pressure": False, "n": 100, "shot_iq_cost": 0.01, "vacc": 0.03, "sq": 0.02},
        {"high_pressure": True, "n": 30, "shot_iq_cost": 0.02, "vacc": 0.00, "sq": -0.02},
    ])
    return PlayerModel(
        player=player, n_serves=n_group, n_returns=int(return_value["n"].sum()),
        serve_profile=serve_profile, serve_policy=None, serve_predictability=serve_pred,
        serve_value=pd.DataFrame(columns=["serve_side", "serve_num", "direction", "n", "win_rate"]),
        return_value=return_value, return_value_pop=return_value_pop, pressure_profile=pp_df,
    )


def _two_stage_world():
    pool = _serve_pool_xyz()
    empty_rally = pd.DataFrame(columns=av._RALLY_EVENT_COLS)
    rally_ideal = ip.build_ideal_policy(
        av.fit_action_value(empty_rally, av.RALLY_CONTEXT, "direction", pp.RALLY_DIR_VOCAB),
        empty_rally,
    )
    ideal_refs = e2.IdealReferences(
        serve_ideal=_serve_ideal(pool), rally_ideal=rally_ideal, rally_decisions=empty_rally,
    )
    references = SimpleNamespace(serve_decisions=pool)
    pop = {"body": (0.45, 1000), "wide": (0.35, 1000)}
    x = _pm("Xx", {"body": (0.5, 60), "wide": (0.5, 60)},
            {"body": (0.50, 100), "wide": (0.30, 100)}, pop)
    y = _pm("Yy", {"body": (0.5, 60), "wide": (0.5, 60)},
            {"body": (0.55, 100), "wide": (0.35, 100)}, pop)
    return x, y, ideal_refs, references


def test_confront_two_stage_preserves_v1_significance():
    x, y, ideal_refs, references = _two_stage_world()
    v1 = engine.build_matchup(x, y)
    m = e2.confront_two_stage(x, y, ideal_refs, references)
    assert isinstance(m, e2.MatchupV2) and m.player_x == "Xx" and m.player_y == "Yy"
    # La V2 conserve TOUTES les assertions V1 et leur significativité (ADR-008 §6.3).
    assert len(m.exploit) == len(v1.exploit)
    assert int(m.exploit["edge_significant"].sum()) == int(v1.exploit["edge_significant"].sum())
    assert all(c in m.exploit.columns for c in e2._TWO_STAGE_COLS)
    # impact_v2 = gap* x edge, ligne à ligne.
    exp = m.exploit
    assert np.allclose(exp["impact_v2"], exp["gap_star"].fillna(0.0) * exp["edge"])
    # two_stage_robust = edge_significant ET gap_robust.
    assert (exp["two_stage_robust"] == (exp["edge_significant"] & exp["gap_robust"])).all()


def test_confront_two_stage_diagnoses_before_crossing():
    x, y, ideal_refs, references = _two_stage_world()
    m = e2.confront_two_stage(x, y, ideal_refs, references)
    # Étape A explicite : Y a une faille robuste en deuce/2nd (joue body, faible) ;
    # X y décide bien (gap ~ 0). Le gap* de l'exploit provient bien de Y.
    fy = m.fail_y[m.fail_y["context"] == "deuce/2nd"].iloc[0]
    assert fy["robust"] and fy["gap"] > 0.1
    gap_exploit = m.exploit[m.exploit["context"] == "deuce/2nd"]["gap_star"].iloc[0]
    assert gap_exploit == pytest.approx(fy["gap"])
    # Bloc 3 (risques) : le gap* vient de X, qui décide bien -> ~ 0.
    fx = m.fail_x[m.fail_x["context"] == "deuce/2nd"].iloc[0]
    assert fx["gap"] == pytest.approx(0.0, abs=1e-6)
