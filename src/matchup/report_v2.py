"""Rapport tactique pré-match en DEUX étapes (V2, ADR-008 §2.3).

Met en forme un `MatchupV2` (`engine_v2.confront_two_stage`, J45) en un livrable
markdown qui rend le raisonnement en deux temps EXPLICITE pour le coach :

  Bloc 1 — Profil décisionnel de Y, **enrichi d'une sous-section « Failles absolues
           de Y »** (écart au joueur idéal, sans adversaire) placée AVANT les zones
           d'exploitation, pour qu'on lise d'abord OÙ Y décide mal dans l'absolu.
  Bloc 2 — Zones d'exploitation : chaque assertion porte DEUX justifications —
           `gap*` (Y décide mal ici, étape A) ET la force de X (X sait punir, edge V1).
  Bloc 3 — Risques : miroir (`gap*_X` × force de Y) + fragilité de X sous pression.

Chaque bloc de confrontation sépare **constats robustes** (`two_stage_robust` :
edge significatif ET faille `gap*` robuste) des **tendances à confirmer** (ADR-007
§2 / J38). Rien sous plancher n'est affiché (`displayable_v2`). La couche
descriptive du Bloc 1 et tous les formateurs de base sont RÉUTILISÉS de la V1
(`report.py`) — on n'ajoute que la logique deux-étapes.

Jalon : J46 — Rapport deux-étapes.
"""

from __future__ import annotations

import pandas as pd

from src.matchup import engine_v2 as e2
from src.matchup.engine_v2 import MatchupV2
from src.matchup.report import (
    BAND_FR, DIRECTION_FR, RALLY_DIR_FR,
    _ci, _pct, _signed_pts, _significance, render_opponent_profile,
)
from src.models.player_model import PlayerModel

# Libellés français du contexte de service (côté × balle).
_SIDE_FR = {"deuce": "côté deuce", "ad": "côté avantage", "d": "côté deuce"}
_NUM_FR = {"1st": "1er service", "2nd": "2e service"}


def _ctx_serve_fr(context: str) -> str:
    """Traduit un contexte de service « deuce/2nd » en « côté deuce (2e service) »."""
    parts = str(context).split("/")
    if len(parts) == 2:
        return f"{_SIDE_FR.get(parts[0], parts[0])} ({_NUM_FR.get(parts[1], parts[1])})"
    return str(context)


def _gap_meta(failles: pd.DataFrame, axis: str) -> dict:
    """Indexe les failles absolues d'un axe par contexte : {context -> (gap, n, status)}.

    Sert à SOURCER la première justification (Y/X décide mal ici) dans les blocs de
    confrontation : la valeur du `gap*`, sa taille d'échantillon et son statut
    (robuste / à confirmer) proviennent du diagnostic absolu (étape A).
    """
    if len(failles) == 0:
        return {}
    sub = failles[failles["axis"] == axis]
    return {r.context: (float(r.gap), int(r.n), r.status) for r in sub.itertuples()}


def render_absolute_weaknesses(failles: pd.DataFrame, player: str, top_n: int = 3) -> str:
    """Sous-section Bloc 1 : failles décisionnelles ABSOLUES d'un joueur (étape A, J43).

    Diagnostic autonome, sans adversaire : les contextes où `player` laisse le plus
    de valeur sur la table vs le joueur idéal, sourcés en `n` et annotés
    robuste / à confirmer. Rien sous plancher n'est affiché (ADR-005 §2).
    """
    lines = [
        f"## Failles absolues de {player} (vs le joueur idéal)",
        f"_Où {player} décide le moins bien dans l'absolu, indépendamment de l'adversaire._",
    ]
    shown = failles[~failles["below_floor"].astype(bool)] if len(failles) else failles
    if len(shown) == 0:
        lines.append("- (aucune faille nette au-dessus du seuil d'échantillon)")
        return "\n".join(lines)
    for axis, label in (("serve", "Au service"), ("rally", "En échange")):
        sub = shown[shown["axis"] == axis].head(top_n)   # déjà trié par gap décroissant
        if len(sub) == 0:
            continue
        lines.append(f"### {label}")
        for r in sub.itertuples():
            ctx = _ctx_serve_fr(r.context) if axis == "serve" else BAND_FR.get(r.context, r.context)
            lines.append(
                f"- **{ctx}** : laisse ~{_signed_pts(r.gap)} vs le joueur idéal "
                f"(n={int(r.n)}) — {r.status}."
            )
    return "\n".join(lines)


def _format_two_stage_serve(rows: pd.DataFrame, gap_meta: dict, confidence: float) -> list[str]:
    """Formate des assertions de SERVICE à deux justifications (gap* du serveur + edge)."""
    out = []
    for r in rows.itertuples():
        gap, gn, status = gap_meta.get(r.context, (r.gap_star, 0, "à confirmer"))
        direction = DIRECTION_FR.get(r.serve_direction, r.serve_direction)
        out.append(
            f"- **{r.server}** décide sous l'optimal en {_ctx_serve_fr(r.context)} "
            f"(~{_signed_pts(gap)} vs le joueur idéal, n={gn}, {status}) ; quand il sert "
            f"**{direction}** ({_pct(r.serve_freq)}, n={int(r.n_serve)}), **{r.returner}** "
            f"le retourne **{_pct(r.return_win_rate)}**"
            f"{_ci(r.return_win_rate_lo, r.return_win_rate_hi, confidence)} "
            f"(moyenne {_pct(r.return_baseline)}"
            f"{_ci(r.return_baseline_lo, r.return_baseline_hi, confidence)}, avantage net "
            f"{_signed_pts(r.edge)}, n={int(r.n_return)}).{_significance(r.edge_significant)}"
        )
    return out


def _format_two_stage_rally(rows: pd.DataFrame, gap_meta: dict, confidence: float) -> list[str]:
    """Formate des assertions d'ÉCHANGE à deux justifications (gap* de l'attaquant + edge)."""
    out = []
    for r in rows.itertuples():
        gap, gn, status = gap_meta.get(r.context, (r.gap_star, 0, "à confirmer"))
        band = BAND_FR.get(r.context, r.context)
        direction = RALLY_DIR_FR.get(r.direction, r.direction)
        out.append(
            f"- **{r.attacker}** décide sous l'optimal en échange depuis une position "
            f"**{band}** (~{_signed_pts(gap)} vs l'idéal, n={gn}, {status}) ; quand il joue "
            f"**{direction}** (n={int(r.n_action)}), **{r.defender}** neutralise "
            f"**{_pct(r.value_win_rate)}**"
            f"{_ci(r.value_win_rate_lo, r.value_win_rate_hi, confidence)} "
            f"(vs {_pct(r.value_baseline)}"
            f"{_ci(r.value_baseline_lo, r.value_baseline_hi, confidence)}, avantage net "
            f"{_signed_pts(r.edge)}, n={int(r.n_value)}).{_significance(r.edge_significant)}"
        )
    return out


def _grouped_section(rows: pd.DataFrame, gap_meta: dict, fmt, top_n: int, confidence: float) -> list[str]:
    """Sépare les assertions affichables en constats robustes / tendances à confirmer.

    `displayable_v2` exclut d'abord tout ce qui est sous plancher ou sans levier
    (edge>0 ET gap*>0). Les lignes `two_stage_robust` (edge significatif ET faille
    robuste) forment les constats ; les autres, les tendances à confirmer (ADR-007 §2).
    """
    disp = e2.displayable_v2(rows)
    if len(disp) == 0:
        return ["- Aucune situation nette au-dessus du seuil d'échantillon."]
    tsr = disp["two_stage_robust"].astype(bool)
    robust = disp[tsr].head(top_n)
    tentative = disp[~tsr].head(top_n)
    lines = []
    if len(robust):
        lines.append("**Constats robustes :**")
        lines += fmt(robust, gap_meta, confidence)
    if len(tentative):
        lines.append("**Tendances à confirmer :**")
        lines += fmt(tentative, gap_meta, confidence)
    return lines or ["- Aucune situation nette au-dessus du seuil d'échantillon."]


def render_two_stage_exploitation(matchup: MatchupV2, top_n: int = 3) -> str:
    """Bloc 2 en deux temps : la faille absolue de Y, puis la force de X qui l'exploite."""
    lines = [
        f"# Bloc 2 — Zones d'exploitation ({matchup.player_x} contre {matchup.player_y})",
        f"_D'abord où {matchup.player_y} décide mal dans l'absolu, puis pourquoi "
        f"{matchup.player_x} est bien placé pour l'exploiter._",
        "",
        "## Au service de l'adversaire",
    ]
    lines += _grouped_section(
        matchup.exploit, _gap_meta(matchup.fail_y, "serve"),
        _format_two_stage_serve, top_n, matchup.confidence,
    )
    lines += ["", "## En échange"]
    lines += _grouped_section(
        matchup.exploit_rally, _gap_meta(matchup.fail_y, "rally"),
        _format_two_stage_rally, top_n, matchup.confidence,
    )
    return "\n".join(lines)


def _pressure_lines(matchup: MatchupV2) -> list[str]:
    """Sous-section pression du Bloc 3 (réutilise la fragilité de X héritée de la V1)."""
    frag, x = matchup.x_pressure, matchup.player_x
    sq_drop = frag.get("sq_drop") if frag else None
    if sq_drop is None or pd.isna(sq_drop):
        return ["- (données de pression insuffisantes)"]
    if sq_drop > 0:
        return [
            f"- **{x}** se dégrade sous pression (SQ {frag['sq_normal']:+.4f} -> "
            f"{frag['sq_pressure']:+.4f}, n={frag['n_pressure']}) ; {matchup.player_y} gagne "
            f"{_pct(matchup.y_return_baseline)} en retour (capacité à créer la pression)."
        ]
    return [
        f"- **{x}** tient sous pression (SQ {frag['sq_normal']:+.4f} -> "
        f"{frag['sq_pressure']:+.4f}, n={frag['n_pressure']})."
    ]


def render_two_stage_risks(matchup: MatchupV2, top_n: int = 3) -> str:
    """Bloc 3 en deux temps (miroir) : faille absolue de X, force de Y, pression."""
    x = matchup.player_x
    lines = [
        f"# Bloc 3 — Risques à gérer ({x})",
        f"_Où {x} décide mal dans l'absolu et où {matchup.player_y} sait le punir ; "
        "plus la fragilité sous pression._",
        "",
        "## Au service",
    ]
    lines += _grouped_section(
        matchup.risks, _gap_meta(matchup.fail_x, "serve"),
        _format_two_stage_serve, top_n, matchup.confidence,
    )
    lines += ["", "## En échange"]
    lines += _grouped_section(
        matchup.risks_rally, _gap_meta(matchup.fail_x, "rally"),
        _format_two_stage_rally, top_n, matchup.confidence,
    )
    lines += ["", "## Sous pression"]
    lines += _pressure_lines(matchup)
    return "\n".join(lines)


def render_report_v2(matchup: MatchupV2, model_y: PlayerModel, top_n: int = 3) -> str:
    """Assemble le rapport deux-étapes complet (Blocs 1, 2, 3).

    Args:
        matchup: `MatchupV2` (`confront_two_stage`, J45).
        model_y: modèle de l'adversaire (couche descriptive du Bloc 1, réutilisée V1).
        top_n: nombre de situations par groupe (constats / tendances).

    Returns:
        Rapport tactique markdown complet, raisonnement en deux temps explicite.
    """
    header = (
        f"# Rapport pré-match (deux étapes) — {matchup.player_x} vs {matchup.player_y}\n"
        f"_Joueur préparé : {matchup.player_x}. Adversaire : {matchup.player_y}. "
        "On lit d'abord la faille absolue, puis pourquoi l'adversaire est placé pour l'exploiter._"
    )
    bloc1 = "\n\n".join([
        render_opponent_profile(model_y),
        render_absolute_weaknesses(matchup.fail_y, matchup.player_y, top_n),
    ])
    return "\n\n".join([
        header,
        bloc1,
        render_two_stage_exploitation(matchup, top_n),
        render_two_stage_risks(matchup, top_n),
    ])


def generate_report_v2(
    model_x: PlayerModel,
    model_y: PlayerModel,
    ideal_refs,
    references,
    top_n: int = 3,
    **matchup_kwargs,
) -> str:
    """Construit le matchup deux-étapes puis génère le rapport complet (raccourci).

    Args:
        model_x: modèle du joueur préparé. model_y: modèle de l'adversaire.
        ideal_refs: références idéales figées (`build_ideal_references`).
        references: `MatchupReferences` (décisions de service de population).
        top_n: nombre de situations par groupe.
        **matchup_kwargs: paramètres de `confront_two_stage` (floor, min_freq, ...).

    Returns:
        Rapport tactique markdown deux-étapes complet.
    """
    matchup = e2.confront_two_stage(model_x, model_y, ideal_refs, references, **matchup_kwargs)
    return render_report_v2(matchup, model_y, top_n)
