"""Tests du moteur V2 étape A — diagnostic absolu (`src/matchup/engine_v2.py`, J44).

Critère de succès du jalon : sur des décisions synthétiques, les failles remontées
correspondent aux contextes où la politique du joueur est DÉLIBÉRÉMENT sous-optimale,
et le diagnostic est produit SANS aucune référence à un adversaire. Couvre aussi
l'anti-fuite (valeur estimée hors des matchs du joueur), le plancher / repli, et
les deux axes (service ET échange).
"""

from types import SimpleNamespace

import pandas as pd
import pytest

from src.matchup import engine_v2 as e2
from src.models import action_value as av
from src.models import ideal_player as ip
from src.models import player_policy as pp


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
