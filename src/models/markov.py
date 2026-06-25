"""Modèle de valeur V(s) et importance I(s) — chaîne de Markov hiérarchique.

Implémente la win probability analytique de Newton & Aslam (2006) sur la
hiérarchie Point → Jeu → Set → Match, ainsi que l'importance d'un point I(s)
au sens de Klaassen & Magnus (2001).

Formules de référence (CLAUDE.md §5) :
    V(s) = P(gagner le point | état courant s)
    I(s) = P(gagner le match | gagner le point t) - P(gagner le match | perdre)

Jalon : J3 — Implémenter V(s) et I(s).
"""

from __future__ import annotations


def prob_win_game(p: float) -> float:
    """Probabilité de gagner un jeu sur service.

    Args:
        p: probabilité de gagner un point sur service.

    Returns:
        Probabilité analytique de remporter le jeu.
    """
    raise NotImplementedError


def prob_win_set(p_serve: float, p_return: float) -> float:
    """Probabilité de gagner un set.

    Args:
        p_serve: probabilité de gagner un point sur son service.
        p_return: probabilité de gagner un point sur le service adverse.

    Returns:
        Probabilité analytique de remporter le set.
    """
    raise NotImplementedError


def prob_win_match(p_serve: float, p_return: float, best_of: int = 3) -> float:
    """Probabilité de gagner le match.

    Args:
        p_serve: probabilité de gagner un point sur son service.
        p_return: probabilité de gagner un point sur le service adverse.
        best_of: nombre de sets gagnants (3 ou 5).

    Returns:
        Probabilité analytique de remporter le match.
    """
    raise NotImplementedError


def compute_V(state: dict, p_serve: float, p_return: float) -> float:
    """Calcule V(s) : probabilité de gagner le match depuis un état de score.

    Args:
        state: état de Markov (CLAUDE.md §9).
        p_serve: probabilité de gagner un point sur son service.
        p_return: probabilité de gagner un point sur le service adverse.

    Returns:
        Win probability dans l'état `state`.
    """
    raise NotImplementedError


def compute_I(state: dict, p_serve: float, p_return: float) -> float:
    """Calcule l'importance I(s) d'un point : sensibilité de V au résultat du point.

    Args:
        state: état de Markov (CLAUDE.md §9).
        p_serve: probabilité de gagner un point sur son service.
        p_return: probabilité de gagner un point sur le service adverse.

    Returns:
        I(s) = V(s | point gagné) - V(s | point perdu).
    """
    raise NotImplementedError
