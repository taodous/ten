"""Profil décisionnel du joueur : policy π_p(a_t | s_t).

Estime, par behavioral cloning sur l'historique d'un joueur, la distribution des
actions qu'il choisit dans une situation donnée :
    π_p(a_t | s_t) = P(joueur p choisit l'action a dans la situation s)

Ce profil alimente le moteur de matchup pour confronter les tendances de X et Y.

Voir CLAUDE.md §5.4.

Jalon : Phase 1 (extraction et encodage), préparé en Phase 0.
"""

from __future__ import annotations

import pandas as pd


def fit_policy(player_actions: pd.DataFrame) -> "PlayerPolicy":
    """Apprend la policy d'un joueur par behavioral cloning.

    Args:
        player_actions: DataFrame des paires (état, action) observées pour le
            joueur.

    Returns:
        Objet `PlayerPolicy` entraîné.
    """
    raise NotImplementedError


class PlayerPolicy:
    """Policy décisionnelle d'un joueur estimée sur son historique.

    Encapsule π_p(a | s) et permet d'interroger la distribution d'actions du
    joueur dans une situation donnée.
    """

    def __init__(self, player_id: str) -> None:
        """Initialise une policy vide pour un joueur.

        Args:
            player_id: identifiant du joueur (nom canonique MCP).
        """
        raise NotImplementedError

    def action_distribution(self, state: dict) -> dict:
        """Retourne la distribution de probabilité des actions dans un état.

        Args:
            state: état de Markov / situationnel (CLAUDE.md §9).

        Returns:
            Dictionnaire {action: probabilité} sommant à 1.
        """
        raise NotImplementedError
