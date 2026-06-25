"""Heatmaps de zones du court (tendances directionnelles et patterns).

Visualise les distributions d'actions d'un joueur sur la grille tactique
(CLAUDE.md §7) : directions de service par côté/score, zones de frappe en
échange, déformation sous pression. Support visuel du Bloc 1 du rapport.

Jalon : Phase 2+. Squelette posé en Phase 0.
"""

from __future__ import annotations

import pandas as pd


def serve_direction_heatmap(player_actions: pd.DataFrame, side: str):
    """Trace la heatmap des directions de service d'un joueur pour un côté donné.

    Args:
        player_actions: actions de service du joueur.
        side: "deuce" ou "advantage".

    Returns:
        Figure matplotlib de la heatmap.
    """
    raise NotImplementedError


def court_zone_heatmap(player_actions: pd.DataFrame):
    """Trace la heatmap d'occupation/frappe des zones du court en échange.

    Args:
        player_actions: actions en échange du joueur projetées sur les zones.

    Returns:
        Figure matplotlib de la heatmap.
    """
    raise NotImplementedError
