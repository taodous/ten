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
        [{"serve_num": "2nd", "direction": d, "n": n, "win_rate": wr}
         for d, (wr, n) in return_rates.items()]
    )
    return_value_pop = pd.DataFrame(
        [{"serve_num": "2nd", "direction": d, "n": n, "win_rate": wr}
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


def test_returner_baseline_weighted():
    x, _ = _x_and_y()
    # (0.50*100 + 0.30*100) / 200 = 0.40.
    assert engine._returner_baseline(x) == pytest.approx(0.40)


def test_structural_body_advantage_not_surfaced():
    """Le corps mieux retourné par TOUT LE MONDE ne doit PAS remonter (artefact)."""
    # X reproduit exactement l'avantage body de la population -> edge net = 0.
    pop = {"body": (0.50, 1000), "wide": (0.30, 1000)}
    x = _model("X", serve_dirs={"body": (0.5, 60), "wide": (0.5, 60)},
               return_rates={"body": (0.50, 100), "wide": (0.30, 100)}, pop_rates=pop)
    y = _model("Y", serve_dirs={"body": (0.5, 60), "wide": (0.5, 60)},
               return_rates={"body": (0.50, 100), "wide": (0.30, 100)}, pop_rates=pop)
    mu = engine.build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15)
    body = mu.exploit[mu.exploit["serve_direction"] == "body"].iloc[0]
    assert body["edge"] == pytest.approx(0.0)
    # Aucune opportunité à edge > 0 : l'avantage body était purement structurel.
    assert (mu.exploit["edge"] <= 0).all()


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
