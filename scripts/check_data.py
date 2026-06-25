"""Script de vérification J0 — confirme que les données MCP sont lisibles.

Charge les données point-par-point hommes du MCP et affiche leur `.shape`, les 5
premières lignes et la liste des colonnes. Critère de succès J0 : un shape
cohérent (plusieurs centaines de milliers de lignes).

NB : le MCP découpe désormais les points en fichiers par décennie
(`charting-m-points-to-2009.csv`, `-2010s.csv`, `-2020s.csv`). Le script utilise
le fichier consolidé `charting-m-points.csv` s'il existe, sinon il agrège
automatiquement les fichiers découpés. Le schéma brut (14 colonnes) est plus
mince que celui décrit dans CLAUDE.md §4 : les colonnes dérivées (isAce,
rallyCount, isUnforced...) sont calculées en J1 à partir des codes `1st`/`2nd`.

Usage :
    python scripts/check_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Répertoire des données brutes MCP (relatif à la racine du projet).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MCP_DIR = PROJECT_ROOT / "data" / "raw" / "mcp"
# Fichier consolidé (si présent) sinon fichiers découpés par décennie.
POINTS_CSV = MCP_DIR / "charting-m-points.csv"
POINTS_PARTS = sorted(MCP_DIR.glob("charting-m-points-*.csv"))


def main() -> int:
    """Charge les points MCP hommes et affiche un résumé de contrôle.

    Returns:
        Code de sortie : 0 si les données se chargent, 1 sinon.
    """
    if POINTS_CSV.exists():
        sources = [POINTS_CSV]
    elif POINTS_PARTS:
        sources = POINTS_PARTS
    else:
        print(f"[ERREUR] Aucun fichier de points trouvé dans {MCP_DIR}", file=sys.stderr)
        print(
            "Clonez d'abord le repo MCP :\n"
            "  git clone https://github.com/JeffSackmann/tennis_MatchChartingProject "
            "data/raw/mcp",
            file=sys.stderr,
        )
        return 1

    # low_memory=False : colonnes de séquence hétérogènes (codes texte).
    df = pd.concat(
        [pd.read_csv(p, low_memory=False) for p in sources], ignore_index=True
    )

    print("Sources      :")
    for p in sources:
        print(f"  - {p.name}")
    print(f"Shape        : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    print()
    print("5 premieres lignes :")
    print(df.head())
    print()
    print(f"Colonnes ({len(df.columns)}) :")
    for col in df.columns:
        print(f"  - {col}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
