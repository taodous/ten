"""Moteur de matchup : confrontation des profils décisionnels X vs Y.

Croise la policy de chaque joueur (π_X, π_Y) avec le modèle de valeur V(s) pour
identifier les situations exploitables et les risques. Produit la matière brute
des trois blocs du rapport pré-match (CLAUDE.md §2).

Jalon : Phase 2 — MVP matchup. Squelette posé en Phase 0.
"""

from __future__ import annotations

from src.models.player_policy import PlayerPolicy


def find_exploitation_zones(policy_x: PlayerPolicy, policy_y: PlayerPolicy) -> list[dict]:
    """Identifie les situations où les tendances de Y rencontrent les forces de X.

    Args:
        policy_x: policy du joueur analysé (X).
        policy_y: policy de l'adversaire (Y).

    Returns:
        Liste de zones d'exploitation, chacune quantifiée avec sa taille
        d'échantillon (Bloc 2 du rapport).
    """
    raise NotImplementedError


def find_risk_zones(policy_x: PlayerPolicy, policy_y: PlayerPolicy) -> list[dict]:
    """Identifie les faiblesses de X exposées par le style de Y.

    Args:
        policy_x: policy du joueur analysé (X).
        policy_y: policy de l'adversaire (Y).

    Returns:
        Liste de risques à gérer (Bloc 3 du rapport).
    """
    raise NotImplementedError


def build_matchup(policy_x: PlayerPolicy, policy_y: PlayerPolicy) -> dict:
    """Construit l'analyse de matchup complète X vs Y.

    Args:
        policy_x: policy du joueur analysé (X).
        policy_y: policy de l'adversaire (Y).

    Returns:
        Dictionnaire structuré (profil de Y, zones d'exploitation, risques)
        prêt pour la génération du rapport.
    """
    raise NotImplementedError
