"""Chargement des données brutes du Match Charting Project (MCP).

Ce module est le point d'entrée du pipeline de données. Il lit les fichiers CSV
bruts du MCP et expose des DataFrames prêts à être consommés par `encoder` et
`score_parser`.

Le MCP découpe désormais les points par décennie
(`charting-{g}-points-to-2009.csv`, `-2010s.csv`, `-2020s.csv`). `load_points`
utilise le fichier consolidé `charting-{g}-points.csv` s'il existe, sinon agrège
automatiquement les fichiers découpés.

Schéma brut réel (14 colonnes) : match_id, Pt, Set1, Set2, Gm1, Gm2, Pts, Gm#,
TbSet, Svr, 1st, 2nd, Notes, PtWinner. Les colonnes dérivées (isAce, rallyCount,
isUnforced...) sont calculées par `encoder.derive_point_features`.

Jalon : J1 — Parser les données brutes MCP.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Racine des données brutes MCP (gitignorée, clonée en J0).
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "mcp"

# Colonnes de score à typer en entier (le reste reste en texte/objet).
_INT_COLUMNS = ("Pt", "Set1", "Set2", "Gm1", "Gm2", "TbSet", "Svr", "PtWinner")
# Colonnes de séquence de codes : toujours manipulées comme du texte.
_SEQ_COLUMNS = ("1st", "2nd")


def _resolve_point_files(gender: str, raw_dir: Path) -> list[Path]:
    """Liste les fichiers de points à charger pour un genre donné.

    Préfère le fichier consolidé `charting-{gender}-points.csv`. À défaut,
    retourne les fichiers découpés par décennie triés chronologiquement.

    Args:
        gender: "m" (hommes) ou "w" (femmes).
        raw_dir: répertoire racine des CSV MCP.

    Returns:
        Liste non vide de chemins de fichiers de points.

    Raises:
        FileNotFoundError: si aucun fichier de points n'est trouvé.
    """
    consolidated = raw_dir / f"charting-{gender}-points.csv"
    if consolidated.exists():
        return [consolidated]

    parts = sorted(raw_dir.glob(f"charting-{gender}-points-*.csv"))
    if parts:
        return parts

    raise FileNotFoundError(
        f"Aucun fichier de points '{gender}' trouvé dans {raw_dir}. "
        "Clonez le repo MCP : git clone "
        "https://github.com/JeffSackmann/tennis_MatchChartingProject data/raw/mcp"
    )


def load_points(gender: str = "m", raw_dir: Path | None = None) -> pd.DataFrame:
    """Charge le fichier point-par-point du MCP.

    Args:
        gender: "m" (hommes) ou "w" (femmes).
        raw_dir: répertoire racine des CSV MCP. Par défaut `RAW_DIR`.

    Returns:
        DataFrame des points (une ligne par point joué). Les colonnes de
        séquence ("1st", "2nd") sont garanties non nulles (chaîne vide si
        absente) ; les colonnes de score sont typées en entier.
    """
    raw_dir = raw_dir or RAW_DIR
    files = _resolve_point_files(gender, raw_dir)

    # low_memory=False : colonnes de séquence hétérogènes (codes texte).
    frames = [pd.read_csv(f, low_memory=False) for f in files]
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

    # Les séquences sont du texte ; NaN -> "" pour simplifier le parsing aval.
    for col in _SEQ_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    # Typage des colonnes de score en entier nullable (tolère les valeurs vides).
    for col in _INT_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    return df


def load_matches(gender: str = "m", raw_dir: Path | None = None) -> pd.DataFrame:
    """Charge les métadonnées des matchs (`charting-{gender}-matches.csv`).

    Args:
        gender: "m" (hommes) ou "w" (femmes).
        raw_dir: répertoire racine des CSV MCP. Par défaut `RAW_DIR`.

    Returns:
        DataFrame des matchs, identifié par `match_id`.

    Raises:
        FileNotFoundError: si le fichier de matchs est absent.
    """
    raw_dir = raw_dir or RAW_DIR
    path = raw_dir / f"charting-{gender}-matches.csv"
    if not path.exists():
        raise FileNotFoundError(f"Fichier de matchs introuvable : {path}")

    # Certains fichiers -matches- ont des lignes mal formées : on est tolérant.
    return pd.read_csv(path, low_memory=False, on_bad_lines="skip")


def load_data_dictionary(raw_dir: Path | None = None) -> str:
    """Lit le `data_dictionary.txt` décrivant les colonnes et la notation.

    Args:
        raw_dir: répertoire racine des CSV MCP. Par défaut `RAW_DIR`.

    Returns:
        Contenu textuel du dictionnaire de données.

    Raises:
        FileNotFoundError: si le dictionnaire est absent.
    """
    raw_dir = raw_dir or RAW_DIR
    path = raw_dir / "data_dictionary.txt"
    if not path.exists():
        raise FileNotFoundError(f"Dictionnaire introuvable : {path}")

    return path.read_text(encoding="utf-8", errors="replace")
