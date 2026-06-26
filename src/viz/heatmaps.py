"""Heatmaps de tendances directionnelles (support visuel du Bloc 1).

Visualise les distributions d'actions d'un joueur : direction de service par
contexte (côté Deuce/Avantage × balle 1er/2e). La grille de zones de court fine
(CLAUDE.md §7) nécessite des données de tracking (Phase 1-2, backlog) et n'est
donc pas tracée ici.

Toutes les fonctions retournent une `Figure` matplotlib (aucun affichage forcé),
réutilisable dans le rapport (J13) ou un notebook.

Jalon : J14 — Visualisations.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from src.models.player_model import PlayerModel
from src.models.player_policy import SERVE_DIR_VOCAB

# Ordre d'affichage des contextes et libellés.
_CONTEXT_ORDER = [("deuce", "1st"), ("ad", "1st"), ("deuce", "2nd"), ("ad", "2nd")]
_DIRECTION_LABELS = {"wide": "extérieur", "body": "corps", "t": "au T"}


def serve_direction_heatmap(model: PlayerModel, ax: "plt.Axes | None" = None) -> "plt.Figure":
    """Heatmap des fréquences de direction de service par contexte.

    Lignes = contextes (côté × balle), colonnes = directions (extérieur / corps /
    au T). La couleur encode la fréquence ; chaque cellule est annotée.

    Args:
        model: modèle joueur (J11).
        ax: axes matplotlib optionnels (sinon une figure est créée).

    Returns:
        Figure matplotlib.
    """
    profile = model.serve_profile
    directions = list(SERVE_DIR_VOCAB)  # wide, body, t
    rows = [c for c in _CONTEXT_ORDER if ((profile["serve_side"] == c[0]) & (profile["serve_num"] == c[1])).any()]

    grid = np.full((max(len(rows), 1), len(directions)), np.nan)
    for i, (side, num) in enumerate(rows):
        sub = profile[(profile["serve_side"] == side) & (profile["serve_num"] == num)]
        freq = dict(zip(sub["direction"], sub["freq"]))
        for j, d in enumerate(directions):
            grid[i, j] = freq.get(d, 0.0)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3.6))
    else:
        fig = ax.figure

    im = ax.imshow(grid, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(directions)))
    ax.set_xticklabels([_DIRECTION_LABELS.get(d, d) for d in directions])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{s} / {n}" for s, n in rows])
    ax.set_title(f"Direction de service — {model.player}")

    for i in range(len(rows)):
        for j in range(len(directions)):
            val = grid[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{100 * val:.0f}%", ha="center", va="center",
                        color="black" if val < 0.6 else "white", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="fréquence")
    fig.tight_layout()
    return fig
