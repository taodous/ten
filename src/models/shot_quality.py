"""Shot Quality : distinction sélection (Shot IQ) vs exécution (VACC).

Cœur différenciant du projet (Chan, Fearing et al. 2021). Décompose la qualité
d'un coup en :
    SQ_t = Shot_IQ_t + VACC_t
    SQ_t = V(s_{t+1}) - V(s_t)                 (variation de win probability)
    Shot_IQ_t = V(s | a_optimal) - V(s | a_chosen)   (qualité de la décision)
    VACC_t = qualité de l'exécution (placement réel vs intention)

Métrique de point dérivée :
    PQ = max_t V(s_t) - V(s_0)   OU   Σ_t γ^(T-t) · SQ_t

Voir CLAUDE.md §5.3 et §5.4.

Jalon : J4 — Calculer SQ_t sur un match réel.
"""

from __future__ import annotations

import pandas as pd

# Facteur d'actualisation pour la somme pondérée de Point Quality.
GAMMA = 0.95


def shot_quality(v_before: float, v_after: float) -> float:
    """Calcule SQ_t = V(s_{t+1}) - V(s_t) pour un coup.

    Args:
        v_before: win probability avant le coup, V(s_t).
        v_after: win probability après le coup, V(s_{t+1}).

    Returns:
        Variation de win probability attribuée au coup.
    """
    raise NotImplementedError


def shot_iq(v_optimal: float, v_chosen: float) -> float:
    """Calcule Shot_IQ_t : coût décisionnel de l'action choisie vs optimale.

    Args:
        v_optimal: valeur de l'action optimale, V(s | a_optimal).
        v_chosen: valeur de l'action effectivement choisie, V(s | a_chosen).

    Returns:
        Shot_IQ_t = V(s | a_optimal) - V(s | a_chosen).
    """
    raise NotImplementedError


def point_quality(v_sequence: list[float], method: str = "peak") -> float:
    """Calcule la Point Quality d'un point à partir de la trajectoire de V.

    Args:
        v_sequence: suite des V(s_t) le long du point, du service à la fin.
        method: "peak" (max V - V0) ou "discounted" (somme pondérée des SQ_t).

    Returns:
        Score de qualité du point.
    """
    raise NotImplementedError


def compute_match_sq(points: pd.DataFrame) -> pd.DataFrame:
    """Calcule SQ_t coup par coup pour l'ensemble d'un match.

    Args:
        points: DataFrame point-par-point d'un match, états et V(s) disponibles.

    Returns:
        DataFrame long (une ligne par coup) avec SQ_t et ses composantes.
    """
    raise NotImplementedError
