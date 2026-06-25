"""Graphiques de patterns et de métriques (V, SQ, importance).

Visualisations non spatiales : trajectoires de win probability au cours d'un
point, distributions de Shot Quality, évolution des décisions sous pression.
Support visuel des Blocs 2 et 3 du rapport.

Jalon : Phase 2+. Squelette posé en Phase 0.
"""

from __future__ import annotations

import pandas as pd


def plot_win_probability(v_sequence: list[float]):
    """Trace la trajectoire de V(s) le long d'un point.

    Args:
        v_sequence: suite des V(s_t) du service à la fin du point.

    Returns:
        Figure matplotlib de la courbe de win probability.
    """
    raise NotImplementedError


def plot_shot_quality_distribution(sq_values: pd.Series):
    """Trace la distribution des valeurs de Shot Quality d'un joueur.

    Args:
        sq_values: série des SQ_t observés.

    Returns:
        Figure matplotlib de la distribution.
    """
    raise NotImplementedError
