"""Moteur de matchup : confrontation des profils décisionnels X vs Y.

Croise deux `PlayerModel` (J11) pour produire la matière des Blocs 2 et 3 du
rapport pré-match (CLAUDE.md §2), X étant le joueur préparé et Y l'adversaire.

Idée directrice : une situation est exploitable quand un joueur est PRÉVISIBLE
(sa policy π concentre la probabilité sur une direction) et que l'adversaire est
FORT contre cette direction (sa valeur de retour y dépasse sa moyenne).

L'avantage (`edge`) est mesuré en DIFFÉRENCE-DE-DIFFÉRENCES, à TYPE de service
constant (1er/2e), pour éviter un artefact connu : le corps, majoritairement un
2e service plus lent, est mieux retourné par TOUT LE MONDE. On compare donc le
sur-rendement du retourneur sur une direction (vs sa moyenne sur le même type de
service) au sur-rendement moyen de la population sur cette même direction. Seul
le différentiel propre au matchup subsiste — le corps ne remonte plus par défaut.

- Bloc 2 — ZONES D'EXPLOITATION : Y sert de façon prévisible et X retourne bien
  la direction favorite de Y.
- Bloc 3 — RISQUES : symétrique — X sert de façon prévisible et Y retourne bien ;
  complété par la fragilité de X sous pression (Shot_IQ/VACC) face à un bon
  retourneur Y (qui crée la pression).

Chaque situation est chiffrée (probabilité, valeur, avantage) et accompagnée de
ses tailles d'échantillon. Tri par impact = prévisibilité × avantage du retourneur.

Jalon : J12 — Moteur matchup.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.models.player_model import PlayerModel


def _returner_baseline(model: PlayerModel) -> float:
    """Taux de retour global d'un joueur (moyenne pondérée par cellule type × direction)."""
    rv = model.return_value
    if len(rv) == 0 or rv["n"].sum() == 0:
        return float("nan")
    return float((rv["win_rate"] * rv["n"]).sum() / rv["n"].sum())


# Contexte de retour = côté × balle (aligné sur `player_model.RETURN_CONTEXT`).
RETURN_CONTEXT = ["serve_side", "serve_num"]


def _baseline_by_context(rv: pd.DataFrame) -> dict:
    """Taux de retour moyen par CONTEXTE de service (côté × balle), pondéré par n.

    La référence est prise par contexte complet (et non par seule balle) pour que
    l'avantage d'une direction soit comparé à la moyenne du MÊME côté : sinon un
    retourneur globalement meilleur d'un côté biaiserait toutes ses cellules.

    Args:
        rv: table de retour stratifiée (serve_side, serve_num, direction, n, win_rate).

    Returns:
        Dict (serve_side, serve_num) -> taux de retour moyen sur ce contexte.
    """
    out = {}
    if len(rv) == 0:
        return out
    for ctx, grp in rv.groupby(RETURN_CONTEXT):
        tot = float(grp["n"].sum())
        out[tuple(ctx)] = float((grp["win_rate"] * grp["n"]).sum() / tot) if tot > 0 else float("nan")
    return out


def _confront(
    server: PlayerModel, returner: PlayerModel, block: str,
    min_serve: int, min_return: int, min_freq: float,
) -> pd.DataFrame:
    """Confronte les directions de service de `server` à la force de retour de `returner`.

    Balaie TOUTES les directions que `server` joue assez souvent (≥ `min_freq`) et
    mesure, pour chacune, l'avantage du `returner` en DIFFÉRENCE-DE-DIFFÉRENCES à
    contexte de service constant (côté × balle, noté `c`) :

        edge = (R_joueur(c,dir) − R̄_joueur(c)) − (R_pop(c,dir) − R̄_pop(c))

    où R(c,dir) est le taux de retour sur la direction `dir` dans le contexte `c`,
    et R̄(c) la moyenne du retourneur sur ce contexte. Le 1er terme = sur-rendement
    du retourneur ; le 2e = sur-rendement structurel de la population (ex. « le
    corps est mieux retourné partout »), retranché. Une opportunité = direction
    fréquente du serveur où le retourneur sur-performe AU-DELÀ de l'effet structurel
    (edge > 0). Le contexte complet `c` donne à chaque assertion sa propre
    sous-population de retour (anti-doublons, J16).

    Args:
        server: joueur qui sert.
        returner: joueur qui retourne.
        block: étiquette du bloc ("exploit" ou "risk").
        min_serve: effectif minimal de services dans le contexte.
        min_return: effectif minimal de retours sur la cellule type × direction.
        min_freq: fréquence minimale de la direction dans le contexte.

    Returns:
        DataFrame des situations, triées par `impact` (= freq × edge) décroissant.
    """
    # Cellule de retour = contexte de service COMPLET (côté × balle × direction)
    # pour que chaque assertion ait sa propre sous-population (anti-doublons, J16).
    ret_by_cell = returner.return_value.set_index(RETURN_CONTEXT + ["direction"])
    pop_by_cell = returner.return_value_pop.set_index(RETURN_CONTEXT + ["direction"])
    player_base = _baseline_by_context(returner.return_value)
    pop_base = _baseline_by_context(returner.return_value_pop)
    entropy_by_ctx = {
        (r.serve_side, r.serve_num): r.entropy
        for r in server.serve_predictability.itertuples()
    }

    rows = []
    for _, sp in server.serve_profile.iterrows():
        side, num = sp["serve_side"], sp["serve_num"]
        direction = sp["direction"]
        n_serve_ctx, n_serve_dir, freq = int(sp["n_group"]), int(sp["n"]), float(sp["freq"])
        ctx = (side, num)
        cell = (side, num, direction)
        if n_serve_ctx < min_serve or freq < min_freq or cell not in ret_by_cell.index:
            continue
        ret_row = ret_by_cell.loc[cell]
        n_return = int(ret_row["n"])
        if n_return < min_return:
            continue
        ret_win = float(ret_row["win_rate"])
        base = player_base.get(ctx, np.nan)            # moyenne du retourneur sur ce contexte (côté × balle)
        # Effet structurel de la population sur cette cellule (à retrancher).
        pop_edge = np.nan
        if cell in pop_by_cell.index:
            pop_edge = float(pop_by_cell.loc[cell, "win_rate"]) - pop_base.get(ctx, np.nan)
        edge = (ret_win - base) - pop_edge             # avantage PROPRE au matchup
        impact = freq * edge
        rows.append(
            {
                "block": block,
                "context": f"{side}/{num}",
                "server": server.player,
                "returner": returner.player,
                "serve_direction": direction,
                "serve_freq": freq,
                "entropy": float(entropy_by_ctx.get((side, num), np.nan)),
                "return_win_rate": ret_win,
                "return_baseline": base,
                "pop_edge": pop_edge,
                "edge": edge,
                "impact": impact,
                "n_serve": n_serve_dir,
                "n_return": n_return,
            }
        )
    cols = [
        "block", "context", "server", "returner", "serve_direction", "serve_freq",
        "entropy", "return_win_rate", "return_baseline", "pop_edge", "edge", "impact",
        "n_serve", "n_return",
    ]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values("impact", ascending=False).reset_index(drop=True)


def _pressure_fragility(model: PlayerModel) -> dict:
    """Fragilité de X sous pression : dégradation de SQ, décision et exécution.

    Returns:
        Dict : sq_normal, sq_pressure, sq_drop (normal − pression, positif = se
        dégrade), shot_iq_drop, vacc_drop, n_pressure. Valeurs NaN si pas de
        données de pression.
    """
    pp_df = model.pressure_profile.set_index("high_pressure")
    out = {
        "sq_normal": np.nan, "sq_pressure": np.nan, "sq_drop": np.nan,
        "shot_iq_drop": np.nan, "vacc_drop": np.nan, "n_pressure": 0,
    }
    if True in pp_df.index and False in pp_df.index:
        normal, press = pp_df.loc[False], pp_df.loc[True]
        out.update(
            sq_normal=float(normal["sq"]),
            sq_pressure=float(press["sq"]),
            sq_drop=float(normal["sq"] - press["sq"]),
            # Hausse du coût décisionnel et baisse du résidu d'exécution sous pression.
            shot_iq_drop=float(press["shot_iq_cost"] - normal["shot_iq_cost"]),
            vacc_drop=float(normal["vacc"] - press["vacc"]),
            n_pressure=int(press["n"]),
        )
    return out


@dataclass
class Matchup:
    """Analyse de matchup X vs Y (matériau des Blocs 2 et 3).

    Attributes:
        player_x: joueur préparé.
        player_y: adversaire.
        exploit: zones d'exploitation (Bloc 2) — Y prévisible, X retourne bien.
        risks: risques (Bloc 3) — X prévisible, Y retourne bien.
        x_pressure: fragilité de X sous pression (décision/exécution).
        y_return_baseline: taux de retour global de Y (capacité à créer la pression).
    """

    player_x: str
    player_y: str
    exploit: pd.DataFrame
    risks: pd.DataFrame
    x_pressure: dict
    y_return_baseline: float


def build_matchup(
    model_x: PlayerModel,
    model_y: PlayerModel,
    min_serve: int = 20,
    min_return: int = 20,
    min_freq: float = 0.15,
) -> Matchup:
    """Construit l'analyse de matchup complète X vs Y.

    Args:
        model_x: modèle du joueur préparé (X).
        model_y: modèle de l'adversaire (Y).
        min_serve: effectif minimal de services par contexte.
        min_return: effectif minimal de retours par direction.
        min_freq: fréquence minimale d'une direction de service.

    Returns:
        `Matchup` : zones d'exploitation (Bloc 2), risques (Bloc 3), fragilité de
        X sous pression et capacité de retour de Y.
    """
    exploit = _confront(model_y, model_x, "exploit", min_serve, min_return, min_freq)
    risks = _confront(model_x, model_y, "risk", min_serve, min_return, min_freq)
    return Matchup(
        player_x=model_x.player,
        player_y=model_y.player,
        exploit=exploit,
        risks=risks,
        x_pressure=_pressure_fragility(model_x),
        y_return_baseline=_returner_baseline(model_y),
    )


def find_exploitation_zones(model_x: PlayerModel, model_y: PlayerModel, **kwargs) -> pd.DataFrame:
    """Zones d'exploitation (Bloc 2) : Y prévisible et X fort en retour.

    Args:
        model_x: modèle du joueur préparé.
        model_y: modèle de l'adversaire.
        **kwargs: `min_serve`, `min_return`.

    Returns:
        DataFrame des zones d'exploitation, triées par impact.
    """
    return _confront(model_y, model_x, "exploit",
                     kwargs.get("min_serve", 20), kwargs.get("min_return", 20),
                     kwargs.get("min_freq", 0.15))


def find_risk_zones(model_x: PlayerModel, model_y: PlayerModel, **kwargs) -> pd.DataFrame:
    """Risques (Bloc 3) : X prévisible et Y fort en retour.

    Args:
        model_x: modèle du joueur préparé.
        model_y: modèle de l'adversaire.
        **kwargs: `min_serve`, `min_return`.

    Returns:
        DataFrame des risques, triés par impact.
    """
    return _confront(model_x, model_y, "risk",
                     kwargs.get("min_serve", 20), kwargs.get("min_return", 20),
                     kwargs.get("min_freq", 0.15))
