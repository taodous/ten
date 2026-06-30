"""Génération du rapport tactique pré-match (Blocs 1, 2, 3).

Met en forme la sortie du moteur de matchup (J12) et le profil de l'adversaire
(J11) en un livrable markdown lisible, structuré selon CLAUDE.md §2 :
    Bloc 1 — Profil décisionnel de Y (l'adversaire)
    Bloc 2 — Zones d'exploitation
    Bloc 3 — Risques à gérer

Principe : chaque assertion est SOURCÉE par sa métrique et sa taille d'échantillon.

Jalon : J13 — Générateur de rapport 3 blocs.
"""

from __future__ import annotations

import pandas as pd

from src.matchup.engine import Matchup, build_matchup
from src.models.player_model import PlayerModel

# Libellés français des directions de service.
DIRECTION_FR = {"wide": "extérieur", "body": "corps", "t": "au T", "unknown": "inconnu"}


def _pct(x: float) -> str:
    """Formate une proportion [0,1] en pourcentage."""
    return "n/a" if pd.isna(x) else f"{100 * x:.0f}%"


def _signed_pts(x: float) -> str:
    """Formate un écart [0,1] en points de pourcentage signés."""
    return "n/a" if pd.isna(x) else f"{100 * x:+.1f} pts"


def _predictability_label(entropy: float) -> str:
    """Qualifie la prévisibilité depuis l'entropie de π (max log2(3) ≈ 1.58)."""
    if pd.isna(entropy):
        return "inconnue"
    if entropy < 1.0:
        return "prévisible"
    if entropy < 1.4:
        return "modérée"
    return "variée"


def render_opponent_profile(model_y: PlayerModel) -> str:
    """Met en forme le Bloc 1 : profil décisionnel de l'adversaire Y.

    Args:
        model_y: modèle de l'adversaire (J11).

    Returns:
        Section markdown du profil de Y (service, retour, pression).
    """
    y = model_y.player
    lines = [
        f"# Bloc 1 — Profil décisionnel de {y}",
        f"_Basé sur {model_y.n_serves} services et {model_y.n_returns} retours observés._",
        "",
        "## Service — tendances directionnelles",
    ]

    profile = model_y.serve_profile
    pred = model_y.serve_predictability.set_index(["serve_side", "serve_num"])
    if len(profile) == 0:
        lines.append("- (données de service insuffisantes)")
    else:
        order = {"1st": 0, "2nd": 1, "deuce": 0, "ad": 1}
        ctxs = sorted(
            profile.groupby(["serve_num", "serve_side"]).groups,
            key=lambda c: (order.get(c[0], 9), order.get(c[1], 9)),
        )
        for num, side in ctxs:
            sub = profile[(profile["serve_num"] == num) & (profile["serve_side"] == side)]
            sub = sub.sort_values("freq", ascending=False)
            dirs = ", ".join(
                f"{DIRECTION_FR.get(r.direction, r.direction)} {_pct(r.freq)}"
                for r in sub.itertuples()
            )
            n_group = int(sub["n_group"].iloc[0])
            ent = pred.loc[(side, num), "entropy"] if (side, num) in pred.index else float("nan")
            lines.append(
                f"- **{side} / {num}** : {dirs} (n={n_group}) — prévisibilité "
                f"{_predictability_label(ent)}."
            )

    lines += ["", "## Retour — force par type de service et direction subie"]
    rv = model_y.return_value
    if len(rv) == 0:
        lines.append("- (données de retour insuffisantes)")
    else:
        # Bloc 1 reste descriptif : on agrège les côtés (le détail côté × balle ×
        # direction sert au moteur, pas à ce résumé). Moyenne pondérée par n.
        pooled = rv.assign(_w=rv["win_rate"] * rv["n"]).groupby(
            ["serve_num", "direction"], as_index=False
        ).agg(n=("n", "sum"), _w=("_w", "sum"))
        pooled["win_rate"] = pooled["_w"] / pooled["n"]
        num_fr = {"1st": "1er service", "2nd": "2e service"}
        for num in ["1st", "2nd"]:
            sub = pooled[pooled["serve_num"] == num].sort_values("win_rate", ascending=False)
            if len(sub) == 0:
                continue
            dirs = ", ".join(
                f"{DIRECTION_FR.get(r.direction, r.direction)} {_pct(r.win_rate)} (n={int(r.n)})"
                for r in sub.itertuples()
            )
            lines.append(f"- **{num_fr.get(num, num)}** : {dirs} de points gagnés en retour.")

    lines += ["", "## Pression — décision vs exécution"]
    pp_df = model_y.pressure_profile.set_index("high_pressure")
    if True in pp_df.index and False in pp_df.index:
        normal, press = pp_df.loc[False], pp_df.loc[True]
        lines.append(
            f"- En situation normale, SQ moyen {normal['sq']:+.4f} ; sous pression "
            f"{press['sq']:+.4f} (n={int(press['n'])})."
        )
        lines.append(
            f"- Coût décisionnel {normal['shot_iq_cost']:.4f} -> {press['shot_iq_cost']:.4f} ; "
            f"exécution (VACC) {normal['vacc']:+.4f} -> {press['vacc']:+.4f}."
        )
    else:
        lines.append("- (données de pression insuffisantes)")

    return "\n".join(lines)


def _format_situations(df: pd.DataFrame, server_action: str, verb: str, top_n: int) -> list[str]:
    """Formate les situations à edge positif (exploit/risques) en puces sourcées."""
    rows = df[df["edge"] > 0].head(top_n)
    if len(rows) == 0:
        return ["- Aucune situation nette au-dessus du seuil d'échantillon."]
    out = []
    for r in rows.itertuples():
        direction = DIRECTION_FR.get(r.serve_direction, r.serve_direction)
        out.append(
            f"- Quand **{r.server}** sert **{direction}** en **{r.context}** "
            f"({_pct(r.serve_freq)}, n={int(r.n_serve)}), **{r.returner}** {verb} "
            f"**{_pct(r.return_win_rate)}** (sa moyenne dans ce contexte : "
            f"{_pct(r.return_baseline)} ; avantage net {_signed_pts(r.edge)} vs un "
            f"retourneur moyen, n={int(r.n_return)})."
        )
    return out


def render_exploitation(matchup: Matchup, top_n: int = 3) -> str:
    """Met en forme le Bloc 2 : zones d'exploitation (cibler en retour)."""
    lines = [
        f"# Bloc 2 — Zones d'exploitation ({matchup.player_x} en retour)",
        "_Services fréquents de l'adversaire que le joueur préparé punit le mieux._",
        "",
    ]
    lines += _format_situations(
        matchup.exploit, server_action="serve",
        verb="le retourne efficacement", top_n=top_n,
    )
    return "\n".join(lines)


def render_risks(matchup: Matchup, top_n: int = 3) -> str:
    """Met en forme le Bloc 3 : risques à gérer (service de X, pression)."""
    x = matchup.player_x
    lines = [
        f"# Bloc 3 — Risques à gérer ({x} au service et sous pression)",
        "_Services fréquents du joueur préparé que l'adversaire punit, et fragilité sous pression._",
        "",
    ]
    lines += _format_situations(
        matchup.risks, server_action="serve", verb="le punit", top_n=top_n,
    )

    frag = matchup.x_pressure
    lines.append("")
    sq_drop = frag.get("sq_drop")
    if sq_drop is not None and not pd.isna(sq_drop):
        if sq_drop > 0:
            lines.append(
                f"- **{x}** se dégrade sous pression (SQ {frag['sq_normal']:+.4f} -> "
                f"{frag['sq_pressure']:+.4f}, n={frag['n_pressure']}) ; "
                f"{matchup.player_y} gagne {_pct(matchup.y_return_baseline)} en retour "
                f"(capacité à créer la pression)."
            )
        else:
            lines.append(
                f"- **{x}** tient sous pression (SQ {frag['sq_normal']:+.4f} -> "
                f"{frag['sq_pressure']:+.4f}, n={frag['n_pressure']})."
            )
    else:
        lines.append("- (données de pression insuffisantes)")
    return "\n".join(lines)


def render_report(matchup: Matchup, model_y: PlayerModel, top_n: int = 3) -> str:
    """Assemble le rapport pré-match complet (Blocs 1, 2, 3).

    Args:
        matchup: analyse produite par `engine.build_matchup`.
        model_y: modèle de l'adversaire (pour le Bloc 1).
        top_n: nombre de situations par bloc.

    Returns:
        Rapport tactique markdown complet.
    """
    header = (
        f"# Rapport pré-match — {matchup.player_x} vs {matchup.player_y}\n"
        f"_Joueur préparé : {matchup.player_x}. Adversaire : {matchup.player_y}._"
    )
    return "\n\n".join(
        [
            header,
            render_opponent_profile(model_y),
            render_exploitation(matchup, top_n),
            render_risks(matchup, top_n),
        ]
    )


def generate_report(
    model_x: PlayerModel, model_y: PlayerModel, top_n: int = 3, **matchup_kwargs
) -> str:
    """Construit le matchup puis génère le rapport complet (raccourci).

    Args:
        model_x: modèle du joueur préparé.
        model_y: modèle de l'adversaire.
        top_n: nombre de situations par bloc.
        **matchup_kwargs: paramètres de `build_matchup` (min_serve, min_return, min_freq).

    Returns:
        Rapport tactique markdown complet.
    """
    matchup = build_matchup(model_x, model_y, **matchup_kwargs)
    return render_report(matchup, model_y, top_n)
