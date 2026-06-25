"""Encodage du score en état de chaîne de Markov.

Ce module traduit les colonnes de score brutes du MCP (`Set1`, `Set2`, `Gm1`,
`Gm2`, `Pts`, `Svr`, `TB?`) en un état structuré exploitable par le modèle de
valeur V(s). Il gère notamment la subtilité Deuce / Ad-In / Ad-Out et les
tie-breaks.

Voir CLAUDE.md §9 (structure des états) et §10 (gestion du Deuce).

Jalon : J2 — Encoder le score en état de Markov.
"""

from __future__ import annotations

import pandas as pd

# Représentation canonique des points de jeu non numériques.
DEUCE = "Deuce"
AD_IN = "Ad-In"    # avantage au serveur
AD_OUT = "Ad-Out"  # avantage au retourneur


def parse_point_score(pts: str, server: int) -> str:
    """Normalise le score du jeu en cours en une étiquette canonique.

    Args:
        pts: score brut du jeu MCP (ex: "30-15", "40-40", "AD-40").
        server: `1` si Player1 sert, `2` sinon.

    Returns:
        Étiquette canonique du score ("30-15", `DEUCE`, `AD_IN`, `AD_OUT`).
    """
    raise NotImplementedError


def encode_state(row: pd.Series) -> dict:
    """Construit l'état de Markov d'un point à partir d'une ligne de points MCP.

    Args:
        row: ligne du DataFrame point-par-point (une observation = un point).

    Returns:
        Dictionnaire d'état conforme à CLAUDE.md §9 (set1, set2, gm1, gm2,
        pts, server, is_tiebreak, ...).
    """
    raise NotImplementedError


def encode_states(points: pd.DataFrame) -> pd.DataFrame:
    """Encode l'état de Markov pour tous les points d'un DataFrame.

    Args:
        points: DataFrame point-par-point du MCP.

    Returns:
        DataFrame des états encodés, aligné sur `points`.
    """
    raise NotImplementedError
