"""Tests du branchement de I(s) dans le pipeline (`src/models/importance.py`).

Couvre `compute_point_importance` (délégation au solveur unique de `markov`),
`tag_pressure_points` (colonne I(s) + seuil empirique `is_high_importance`) et
`pressure_effect` (comparaison des métriques par tercile d'importance). Voir
ADR-006 (I(s) continu + catégories discrètes) et J32.
"""

import numpy as np
import pandas as pd
import pytest

from src.data import score_parser
from src.models import importance as imp
from src.models import markov


# Mélange de points routiniers (début de jeu/set) et de forte pression
# (break points en fin de set, un set partout) pour tester la cohérence de I(s).
_POINTS = pd.DataFrame(
    {
        "Set1": [0, 0, 0, 0, 1, 0],
        "Set2": [0, 0, 1, 0, 0, 0],
        "Gm1": [3, 0, 4, 5, 5, 1],
        "Gm2": [4, 0, 5, 4, 4, 2],
        "Pts": ["30-40", "0-0", "40-30", "40-AD", "AD-40", "15-30"],
        "Svr": [1, 2, 1, 1, 2, 1],
        "TbSet": [0, 0, 0, 0, 0, 0],
    }
)


def _states():
    return score_parser.encode_states(_POINTS)


def test_no_notimplemented_left():
    # Garde-fou : le skeleton (raise NotImplementedError) a bien été remplacé.
    states = _states()
    imp.tag_pressure_points(states)  # ne doit pas lever NotImplementedError
    tagged = imp.tag_pressure_points(states)
    tagged["shot_iq"] = 0.0
    imp.pressure_effect(tagged)


def test_compute_point_importance_delegates_to_markov():
    states = _states()
    got = imp.compute_point_importance(states)
    assert list(got.index) == list(states.index)
    # Valeur identique à un appel direct du solveur unique (pas de duplication).
    for idx, row in states.iterrows():
        assert got[idx] == pytest.approx(markov.point_importance(row))
    assert (got >= 0).all()


def test_compute_point_importance_requires_state_cols():
    with pytest.raises(KeyError):
        imp.compute_point_importance(pd.DataFrame({"foo": [1, 2]}))


def test_tag_pressure_points_adds_columns_and_keeps_discrete():
    states = _states()
    states["break_point"] = [True, False, False, True, True, False]  # colonne discrète pré-existante
    tagged = imp.tag_pressure_points(states)
    assert "point_importance" in tagged.columns
    assert "is_high_importance" in tagged.columns
    # Les colonnes déjà présentes sont conservées.
    assert "break_point" in tagged.columns
    assert "is_tiebreak" in tagged.columns
    assert tagged["break_point"].tolist() == states["break_point"].tolist()
    assert tagged["is_high_importance"].dtype == bool


def test_high_importance_threshold_is_empirical_percentile():
    states = _states()
    tagged = imp.tag_pressure_points(states, percentile=75.0)
    threshold = np.percentile(tagged["point_importance"], 75.0)
    expected = tagged["point_importance"] >= threshold
    assert tagged["is_high_importance"].tolist() == expected.tolist()
    # Un percentile plus haut ne peut pas élargir l'ensemble des points "importants".
    stricter = imp.tag_pressure_points(states, percentile=90.0)
    assert stricter["is_high_importance"].sum() <= tagged["is_high_importance"].sum()


def test_importance_higher_on_break_points():
    # Cohérence : I(s) moyen des break points > I(s) moyen des points routiniers.
    states = _states()
    imps = imp.compute_point_importance(states)
    # Break points construits dans _POINTS : indices 0, 3, 4 ; routine : 1, 2, 5.
    bp = imps.iloc[[0, 3, 4]].mean()
    routine = imps.iloc[[1, 2, 5]].mean()
    assert bp > routine


def test_pressure_effect_terciles_and_counts():
    states = _states()
    tagged = imp.tag_pressure_points(states)
    tagged["shot_iq"] = np.linspace(0.0, 1.0, len(tagged))
    tagged["vacc"] = np.linspace(1.0, 0.0, len(tagged))
    tagged["sq"] = 0.5
    eff = imp.pressure_effect(tagged)
    assert eff["n"].sum() == len(tagged)
    # Les métriques disponibles sont agrégées.
    for col in ("shot_iq", "vacc", "sq"):
        assert col in eff.columns


def test_pressure_effect_requires_importance_column():
    with pytest.raises(KeyError):
        imp.pressure_effect(pd.DataFrame({"shot_iq": [0.1, 0.2]}))


def test_pressure_effect_tolerates_tied_importance():
    # Valeurs I(s) très répétées : les bords de terciles se dupliquent ; pas d'erreur.
    df = pd.DataFrame(
        {"point_importance": [0.1] * 8 + [0.5, 0.9], "shot_iq": np.arange(10.0)}
    )
    eff = imp.pressure_effect(df)
    assert eff["n"].sum() == 10
    assert "shot_iq" in eff.columns
