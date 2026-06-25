"""Chargement des données brutes du Match Charting Project (MCP).

Ce module est le point d'entrée du pipeline de données. Il lit les fichiers CSV
bruts du MCP (`charting-m-points.csv`, `charting-m-matches.csv`, etc.), applique
un nettoyage minimal (types, valeurs manquantes) et expose des DataFrames prêts à
être consommés par `score_parser` et `encoder`.

Jalon : J1 — Parser les données brutes MCP.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Racine des données brutes MCP (gitignorée, clonée en J0).
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "mcp"


def load_points(gender: str = "m", raw_dir: Path | None = None) -> pd.DataFrame:
    """Charge le fichier point-par-point du MCP.

    Args:
        gender: "m" (hommes) ou "w" (femmes).
        raw_dir: répertoire racine des CSV MCP. Par défaut `RAW_DIR`.

    Returns:
        DataFrame des points avec une ligne par point joué.
    """
    raise NotImplementedError


def load_matches(gender: str = "m", raw_dir: Path | None = None) -> pd.DataFrame:
    """Charge les métadonnées des matchs (`charting-{gender}-matches.csv`).

    Args:
        gender: "m" (hommes) ou "w" (femmes).
        raw_dir: répertoire racine des CSV MCP. Par défaut `RAW_DIR`.

    Returns:
        DataFrame des matchs indexé/identifié par `match_id`.
    """
    raise NotImplementedError


def load_data_dictionary(raw_dir: Path | None = None) -> str:
    """Lit le `data_dictionary.txt` décrivant la notation des codes de séquence.

    Args:
        raw_dir: répertoire racine des CSV MCP. Par défaut `RAW_DIR`.

    Returns:
        Contenu textuel du dictionnaire de données.
    """
    raise NotImplementedError
