"""Encodage situationnel des coups (type, direction, profondeur, zone).

Ce module décode les séquences brutes des colonnes `1st` et `2nd` du MCP en
événements de coups structurés (type de coup, direction, issue) et les projette
sur la grille tactique du court (zones, voir CLAUDE.md §7). Sortie : la
représentation situationnelle consommée par les modèles de policy et de shot
quality.

ATTENTION : la notation est complexe — se référer à `data_dictionary.txt`.

Jalon : J1 — Parser les données brutes MCP (codes de séquence).
"""

from __future__ import annotations

import pandas as pd

# Codes de type de coup (CLAUDE.md §4).
SHOT_TYPES = {
    "f": "forehand",
    "b": "backhand",
    "r": "return",
    "s": "serve",
    "v": "volley",
    "o": "overhead",
    "u": "lob",
    "z": "drop_shot",
}

# Codes d'issue de coup (CLAUDE.md §4).
OUTCOME_CODES = {
    "@": "unforced_error",
    "#": "winner",
    "n": "net",
    "w": "wide",
    "d": "deep",
    "x": "forced_error",
}


def parse_sequence(sequence: str) -> list[dict]:
    """Décode une séquence de codes (`1st`/`2nd`) en liste d'événements de coups.

    Args:
        sequence: chaîne brute de codes MCP (ex: "f28@f35n").

    Returns:
        Liste ordonnée d'événements, un dict par coup (shot_type, direction,
        depth, outcome).
    """
    raise NotImplementedError


def encode_action(shot: dict) -> dict:
    """Projette un coup décodé sur la grille tactique (zone cible, profondeur).

    Args:
        shot: événement de coup issu de `parse_sequence`.

    Returns:
        Action structurée conforme à CLAUDE.md §9 (shot_type, direction,
        depth, target_zone).
    """
    raise NotImplementedError


def encode_rally(points: pd.DataFrame) -> pd.DataFrame:
    """Décode et encode l'ensemble des échanges d'un DataFrame de points.

    Args:
        points: DataFrame point-par-point du MCP.

    Returns:
        DataFrame long (une ligne par coup) avec les actions encodées.
    """
    raise NotImplementedError
