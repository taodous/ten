"""Analyse des points importants et des effets de pression.

S'appuie sur I(s) (voir `markov.py`) pour identifier les situations à fort enjeu
(break points, fin de set, tie-break) et mesurer la déformation du comportement
des joueurs sous pression (non-iid, Klaassen & Magnus 2001).

Jalon : J3 — Implémenter V(s) et I(s) (volet pression).
"""

from __future__ import annotations

import pandas as pd

# Seuil d'importance au-dessus duquel un point est considéré "sous pression".
HIGH_IMPORTANCE_THRESHOLD = 0.05


def tag_pressure_points(states: pd.DataFrame, importance: pd.Series) -> pd.DataFrame:
    """Annote chaque point avec ses indicateurs de pression.

    Args:
        states: DataFrame des états encodés.
        importance: série I(s) alignée sur `states`.

    Returns:
        `states` enrichi de colonnes booléennes (is_break_point, is_set_point,
        is_high_importance, ...).
    """
    raise NotImplementedError


def pressure_effect(points: pd.DataFrame) -> pd.DataFrame:
    """Mesure l'écart de performance entre points importants et points ordinaires.

    Args:
        points: DataFrame point-par-point enrichi d'indicateurs de pression.

    Returns:
        Tableau agrégé comparant les taux de gain serveur sous pression vs hors
        pression.
    """
    raise NotImplementedError
