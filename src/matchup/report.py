"""Génération du rapport tactique pré-match (Blocs 1, 2, 3).

Met en forme la sortie du moteur de matchup en un livrable lisible pour coach et
joueur, structuré selon CLAUDE.md §2 :
    Bloc 1 — Profil décisionnel de Y (l'adversaire)
    Bloc 2 — Zones d'exploitation
    Bloc 3 — Risques à gérer

Jalon : Phase 2 — MVP matchup. Squelette posé en Phase 0.
"""

from __future__ import annotations


def render_opponent_profile(matchup: dict) -> str:
    """Met en forme le Bloc 1 : profil décisionnel de l'adversaire Y.

    Args:
        matchup: structure produite par `engine.build_matchup`.

    Returns:
        Section textuelle (et références aux visualisations) du profil de Y.
    """
    raise NotImplementedError


def render_report(matchup: dict) -> str:
    """Assemble le rapport pré-match complet (Blocs 1, 2, 3).

    Args:
        matchup: structure produite par `engine.build_matchup`.

    Returns:
        Rapport tactique complet prêt à exporter.
    """
    raise NotImplementedError
