"""Graphiques de patterns et de métriques (support visuel des Blocs 2 et 3).

Visualisations non spatiales :
- force de retour d'un joueur par direction subie (Bloc 1/2) ;
- décision (Shot_IQ) vs exécution (VACC), normal vs pression (Bloc 1/3) ;
- impact des zones d'exploitation / risques d'un matchup (Blocs 2-3) ;
- trajectoire de win probability au cours d'un point.

Toutes les fonctions retournent une `Figure` matplotlib.

Jalon : J14 — Visualisations.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.matchup.engine import Matchup, displayable
from src.models.player_model import PlayerModel

_DIRECTION_LABELS = {"wide": "extérieur", "body": "corps", "t": "au T"}
_PHASE_ORDER = ["service", "retour", "defense", "neutre", "construction", "transition", "filet"]


def return_strength_chart(model: PlayerModel, ax: "plt.Axes | None" = None) -> "plt.Figure":
    """Barres de la force de retour par direction de service subie.

    Args:
        model: modèle joueur (J11).
        ax: axes optionnels.

    Returns:
        Figure matplotlib.
    """
    # Stratifié par type de service : éviter de re-confondre 1er/2e (le corps
    # est surtout un 2e service, mieux retourné par construction). On agrège les
    # côtés (deuce/ad) pour ce résumé visuel — le détail par côté sert au moteur.
    num_short = {"1st": "1er", "2nd": "2e"}
    src = model.return_value
    rv = src.assign(_w=src["win_rate"] * src["n"]).groupby(
        ["serve_num", "direction"], as_index=False
    ).agg(n=("n", "sum"), _w=("_w", "sum"))
    rv["win_rate"] = rv["_w"] / rv["n"]
    rv = rv.sort_values(["serve_num", "win_rate"], ascending=[True, False])
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
    else:
        fig = ax.figure
    labels = [
        f"{_DIRECTION_LABELS.get(r.direction, r.direction)}\n{num_short.get(r.serve_num, r.serve_num)}"
        for r in rv.itertuples()
    ]
    colors = ["steelblue" if r.serve_num == "1st" else "darkorange" for r in rv.itertuples()]
    ax.bar(labels, rv["win_rate"], color=colors)
    base = (rv["win_rate"] * rv["n"]).sum() / rv["n"].sum() if rv["n"].sum() else np.nan
    if not np.isnan(base):
        ax.axhline(base, ls="--", c="k", lw=0.8, label=f"moyenne {100 * base:.0f}%")
        ax.legend()
    ax.set_ylabel("points gagnés en retour")
    ax.set_title(f"Force de retour — {model.player}")
    fig.tight_layout()
    return fig


def pressure_chart(model: PlayerModel, ax: "plt.Axes | None" = None) -> "plt.Figure":
    """Barres décision (Shot_IQ) vs exécution (VACC), normal vs pression.

    Args:
        model: modèle joueur (J11).
        ax: axes optionnels.

    Returns:
        Figure matplotlib.
    """
    pp_df = model.pressure_profile.set_index("high_pressure")
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3.6))
    else:
        fig = ax.figure
    metrics = ["shot_iq_cost", "vacc"]
    labels = ["Shot_IQ (décision)", "VACC (exécution)"]
    normal = [float(pp_df.loc[False, m]) if False in pp_df.index else np.nan for m in metrics]
    press = [float(pp_df.loc[True, m]) if True in pp_df.index else np.nan for m in metrics]
    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x - w / 2, normal, w, label="normal", color="seagreen")
    ax.bar(x + w / 2, press, w, label="pression", color="indianred")
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("proba de point")
    ax.set_title(f"Décision vs exécution — {model.player}")
    ax.legend()
    fig.tight_layout()
    return fig


def matchup_impact_chart(matchup: Matchup, top_n: int = 5, ax: "plt.Axes | None" = None) -> "plt.Figure":
    """Barres horizontales des principales opportunités et risques d'un matchup.

    Args:
        matchup: analyse de matchup (J12).
        top_n: nombre de situations par bloc (edge positif).
        ax: axes optionnels.

    Returns:
        Figure matplotlib.
    """
    def _top(df, sign):
        d = df[df["edge"] > 0].head(top_n)
        return [
            (f"{r.context} {r.serve_direction} ({r.server})", sign * r.impact)
            for r in d.itertuples()
        ]

    items = _top(matchup.exploit, +1) + _top(matchup.risks, -1)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 0.5 * max(len(items), 1) + 1.5))
    else:
        fig = ax.figure
    if items:
        labels = [lbl for lbl, _ in items]
        values = [v for _, v in items]
        colors = ["seagreen" if v >= 0 else "indianred" for v in values]
        ax.barh(range(len(items)), values, color=colors)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
    ax.axvline(0, c="k", lw=0.8)
    ax.set_xlabel("impact (vert = exploitation par X, rouge = risque pour X)")
    ax.set_title(f"Matchup {matchup.player_x} vs {matchup.player_y}")
    fig.tight_layout()
    return fig


def palette_chart(model: PlayerModel, ax: "plt.Axes | None" = None) -> "plt.Figure":
    """Barres empilées de la palette : part de chaque compétence par phase de jeu (J24).

    Args:
        model: modèle joueur (avec `palette`, J24).
        ax: axes optionnels.

    Returns:
        Figure matplotlib (une barre empilée par phase).
    """
    pal = model.palette
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 4))
    else:
        fig = ax.figure
    if len(pal) > 0:
        pivot = pal.pivot_table(
            index="game_phase", columns="skill_type", values="freq", fill_value=0.0
        )
        phases = [p for p in _PHASE_ORDER if p in pivot.index]
        pivot = pivot.reindex(phases)
        bottom = np.zeros(len(pivot))
        x = np.arange(len(pivot))
        for skill in pivot.columns:
            vals = pivot[skill].to_numpy()
            ax.bar(x, vals, bottom=bottom, label=skill)
            bottom = bottom + vals
        ax.set_xticks(x)
        ax.set_xticklabels(list(pivot.index), rotation=30, ha="right")
        ax.legend(fontsize=7, ncol=2, loc="upper right")
    ax.set_ylabel("part de la phase")
    ax.set_title(f"Palette par phase — {model.player}")
    fig.tight_layout()
    return fig


def rally_impact_chart(matchup: Matchup, top_n: int = 5, ax: "plt.Axes | None" = None) -> "plt.Figure":
    """Barres horizontales des principaux patterns d'ÉCHANGE exploités / risqués (J24).

    Args:
        matchup: analyse de matchup (avec `exploit_rally`/`risks_rally`, J23).
        top_n: nombre de patterns par bloc (affichables : edge>0 et au-dessus du plancher).
        ax: axes optionnels.

    Returns:
        Figure matplotlib.
    """
    def _top(df, sign):
        d = displayable(df).head(top_n)
        return [
            (f"{r.context}/{r.direction} ({r.attacker})", sign * r.impact)
            for r in d.itertuples()
        ]

    items = _top(matchup.exploit_rally, +1) + _top(matchup.risks_rally, -1)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 0.5 * max(len(items), 1) + 1.5))
    else:
        fig = ax.figure
    if items:
        labels = [lbl for lbl, _ in items]
        values = [v for _, v in items]
        colors = ["seagreen" if v >= 0 else "indianred" for v in values]
        ax.barh(range(len(items)), values, color=colors)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
    ax.axvline(0, c="k", lw=0.8)
    ax.set_xlabel("impact échange (vert = X exploite, rouge = risque pour X)")
    ax.set_title(f"Patterns d'échange {matchup.player_x} vs {matchup.player_y}")
    fig.tight_layout()
    return fig


def plot_win_probability(v_sequence: list[float], ax: "plt.Axes | None" = None) -> "plt.Figure":
    """Trace la trajectoire de valeur le long d'un point.

    Args:
        v_sequence: suite des v(s_t) du service à la fin du point.
        ax: axes optionnels.

    Returns:
        Figure matplotlib de la courbe.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3.2))
    else:
        fig = ax.figure
    ax.plot(range(len(v_sequence)), v_sequence, marker="o", color="steelblue")
    ax.set_xlabel("coup")
    ax.set_ylabel("valeur (serveur gagne le point)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Trajectoire de valeur du point")
    fig.tight_layout()
    return fig
