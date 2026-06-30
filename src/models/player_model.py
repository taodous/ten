"""Modèle joueur agrégé : matériau réutilisable du rapport de matchup (J11).

`PlayerModel` rassemble, pour UN joueur, tout ce que les briques Phase 1 savent
de lui — le matériau des trois blocs du rapport pré-match (CLAUDE.md §2) :

- TENDANCES (J6/J7) : profils directionnels de service et d'échange, policy
  `π_p`, et prévisibilité (entropie de `π_p` par contexte).
- VALEURS (J8) : valeur de ses services par contexte, et FORCE DE RETOUR
  (P(il gagne le point | direction de service subie)).
- DÉCISION / EXÉCUTION (J9/J10) : Shot_IQ (coût décisionnel) et VACC (résidu
  d'exécution) agrégés, en situation normale vs sous pression.

Les références de population (policies + décisions, coûteuses) sont calculées une
fois dans `MatchupReferences`, puis chaque `PlayerModel` est construit à bas coût.
Anti-fuite (ADR-001) : la valeur d'action servant aux agrégats Shot_IQ/VACC d'un
joueur est estimée en EXCLUANT ses propres matchs.

Jalon : J11 — Modèle joueur agrégé.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.models import action_value as av
from src.models import player_policy as pp
from src.models import shot_quality as sq

# Contexte de décision de service (côté × balle).
SERVE_CONTEXT = ["serve_side", "serve_num"]


@dataclass
class MatchupReferences:
    """Références de population partagées entre joueurs (calculées une fois).

    Attributes:
        shots: table de coups de population avec issue (`attach_outcome`).
        serve_decisions: décisions de service de population (avec issue).
        serve_population: policy de population de direction de service.
    """

    shots: pd.DataFrame
    serve_decisions: pd.DataFrame
    serve_population: pp.BCPolicy


def build_references(points: pd.DataFrame, matches: pd.DataFrame) -> MatchupReferences:
    """Construit les références de population à partir d'un ensemble de points.

    Args:
        points: DataFrame point-par-point (idéalement large : population).
        matches: métadonnées de match (`load_matches`).

    Returns:
        `MatchupReferences` (table de coups + décisions + policy de population).
    """
    shots = pp.build_shot_table(points, matches)
    shots = av.attach_outcome(shots, points)
    serve_dec = av.serve_value_events(shots)
    serve_pop = pp.fit_population_policy(
        serve_dec, SERVE_CONTEXT, "direction", pp.SERVE_DIR_VOCAB, alpha=10.0
    )
    return MatchupReferences(shots=shots, serve_decisions=serve_dec, serve_population=serve_pop)


def _entropy(probs: np.ndarray) -> float:
    """Entropie de Shannon (base 2) d'une distribution ; 0 = parfaitement prévisible."""
    p = probs[probs > 0]
    return float(-(p * np.log2(p)).sum())


@dataclass
class PlayerModel:
    """Profil agrégé d'un joueur (J11), matériau des blocs du rapport.

    Attributes:
        player: nom canonique du joueur.
        n_serves: services frappés observés.
        n_returns: retours joués observés.
        serve_profile: directions de service par côté/balle (J6).
        serve_policy: policy `π_p` de direction de service (J7).
        serve_predictability: entropie de `π_p` par contexte (basse = prévisible).
        serve_value: valeur de ses services par contexte/direction (J8).
        return_value: force de retour par CONTEXTE de service (côté × balle) ×
            direction subie (J8/J16). La stratification par `serve_num` neutralise
            le confondant 1er/2e service (le corps, surtout un 2e service plus
            lent, est mieux retourné par construction) ; l'ajout du `serve_side`
            (J16) donne à chaque assertion du moteur sa propre sous-population et
            supprime les cellules de retour dupliquées.
        return_value_pop: même table mais sur TOUS les retourneurs (population).
            Sert de référence pour isoler l'avantage PROPRE au joueur (le corps
            étant mieux retourné par tout le monde, on retranche cet effet moyen).
        pressure_profile: Shot_IQ / VACC moyens, normal vs pression (J9/J10).
        rally_profile: tendance d'échange (J23) — fréquence de direction des coups
            de fond par bande off/déf (origine), miroir de `serve_profile`.
        rally_defense: force du joueur en défense d'échange (J23) — P(il gagne |
            il subit un coup de fond de (bande, direction)), miroir de `return_value`.
        rally_defense_pop: même table sur TOUS les défenseurs (population, J23).
    """

    player: str
    n_serves: int
    n_returns: int
    serve_profile: pd.DataFrame
    serve_policy: pp.BCPolicy
    serve_predictability: pd.DataFrame
    serve_value: pd.DataFrame
    return_value: pd.DataFrame
    return_value_pop: pd.DataFrame
    pressure_profile: pd.DataFrame
    # Axe d'échange (J23) — défauts vides pour la rétrocompat des constructions directes.
    rally_profile: pd.DataFrame = field(default_factory=pd.DataFrame)
    rally_defense: pd.DataFrame = field(default_factory=pd.DataFrame)
    rally_defense_pop: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Style (J24) — palette par phase et distribution de l'axe offensif/défensif.
    palette: pd.DataFrame = field(default_factory=pd.DataFrame)
    off_def: pd.DataFrame = field(default_factory=pd.DataFrame)


def _serve_predictability(policy: pp.BCPolicy) -> pd.DataFrame:
    """Entropie de la policy de service par contexte (côté × balle)."""
    rows = []
    for ctx in policy.context_:
        probs = policy.proba_vec(ctx)
        rows.append(
            {
                "serve_side": ctx[0],
                "serve_num": ctx[1],
                "entropy": _entropy(probs),
                "top_direction": policy.actions[int(np.argmax(probs))],
                "top_prob": float(np.max(probs)),
            }
        )
    return pd.DataFrame(rows).sort_values(["serve_num", "serve_side"]).reset_index(drop=True)


def _serve_value(player_serves: pd.DataFrame) -> pd.DataFrame:
    """Valeur empirique des services du joueur par contexte/direction."""
    if len(player_serves) == 0:
        return pd.DataFrame(columns=SERVE_CONTEXT + ["direction", "n", "win_rate"])
    g = player_serves.groupby(SERVE_CONTEXT + ["direction"])["striker_won"].agg(
        n="size", win_rate="mean"
    ).reset_index()
    return g.sort_values(SERVE_CONTEXT + ["win_rate"], ascending=[True, True, False]).reset_index(drop=True)


# Contexte de retour = contexte de service complet (J16). Conditionner sur le
# côté ET la balle évite que plusieurs assertions de service (ex. deuce/2nd-body
# et ad/2nd-body) ne partagent la MÊME cellule de retour grossière et n'affichent
# des chiffres identiques (cause racine des cellules dupliquées de `_confront`).
RETURN_CONTEXT = ["serve_side", "serve_num"]
_RETURN_COLS = RETURN_CONTEXT + ["direction", "n", "win_rate"]


def _return_value_table(faced: pd.DataFrame) -> pd.DataFrame:
    """Agrège une table de retours (shot_index==0) par CONTEXTE de service × direction.

    Le contexte = côté (deuce/ad) × balle (1er/2e), soit la même granularité que
    les assertions du moteur de matchup. Sans le côté, deuce et ad d'une même
    balle/direction retombent sur une cellule unique → chiffres dupliqués (J16).

    Args:
        faced: coups de service subis, avec `serve_side`, `serve_num`,
            `direction`, `striker_won`.

    Returns:
        DataFrame : serve_side, serve_num, direction, n, win_rate (part de points
        gagnés par le retourneur).
    """
    if len(faced) == 0:
        return pd.DataFrame(columns=_RETURN_COLS)
    # striker_won est ici l'issue du SERVEUR ; le retourneur gagne = 1 - striker_won.
    faced = faced.assign(returner_won=1.0 - faced["striker_won"])
    g = (
        faced.groupby(RETURN_CONTEXT + ["direction"])["returner_won"]
        .agg(n="size", win_rate="mean")
        .reset_index()
    )
    return g.sort_values(RETURN_CONTEXT + ["win_rate"], ascending=[True, True, False]).reset_index(drop=True)


def _return_value(shots: pd.DataFrame, player: str) -> pd.DataFrame:
    """Force de retour du joueur, stratifiée par CONTEXTE de service × direction.

    Stratifiée par côté × balle (J16) : neutralise le confondant 1er/2e service
    (le corps, surtout un 2e service plus lent, est mieux retourné par construction)
    ET distingue le côté deuce du côté ad, sans quoi des assertions de contextes
    différents afficheraient des chiffres de retour identiques.

    Args:
        shots: table de coups de population avec issue et `returner_name`.
        player: joueur considéré comme retourneur.

    Returns:
        DataFrame : serve_side, serve_num, direction, n, win_rate.
    """
    faced = shots[
        (shots["shot_index"] == 0)
        & (shots["returner_name"] == player)
        & shots["direction"].isin(pp.SERVE_DIR_VOCAB)
        & shots["striker_won"].notna()
    ].copy()
    return _return_value_table(faced)


def _return_value_population(shots: pd.DataFrame) -> pd.DataFrame:
    """Force de retour de la POPULATION (tous retourneurs) par contexte × direction.

    Référence pour isoler l'avantage propre à un joueur : si le corps est mieux
    retourné par tout le monde (effet structurel), on le retranche pour ne garder
    que le différentiel spécifique au matchup. Même granularité (côté × balle)
    que `_return_value`.

    Args:
        shots: table de coups de population avec issue.

    Returns:
        DataFrame : serve_side, serve_num, direction, n, win_rate (tous retourneurs).
    """
    faced = shots[
        (shots["shot_index"] == 0)
        & shots["direction"].isin(pp.SERVE_DIR_VOCAB)
        & shots["striker_won"].notna()
    ].copy()
    return _return_value_table(faced)


# --- Axe d'échange (J23) : tendance et défense, miroirs du couple service/retour --
RALLY_CONTEXT = ["off_def_band"]
_RALLY_GROUNDSTROKES = ("forehand", "backhand")


def _rally_shots(shots: pd.DataFrame) -> pd.DataFrame:
    """Coups de fond d'échange exploitables (index ≥ 2, CD/revers, direction connue)."""
    return shots[
        (shots["shot_index"] >= 2)
        & shots["shot_type"].isin(_RALLY_GROUNDSTROKES)
        & shots["direction"].isin(pp.RALLY_DIR_VOCAB)
    ]


def _rally_profile(shots: pd.DataFrame, player: str, min_samples: int = 1) -> pd.DataFrame:
    """Tendance d'échange du joueur : direction des coups de fond par bande off/déf.

    Miroir de `serve_direction_profile` (contexte = `off_def_band` au lieu de
    côté × balle). Mesure « depuis quelle position le joueur joue quelle direction ».

    Returns:
        DataFrame : off_def_band, direction, n, n_group, freq.
    """
    own = _rally_shots(shots)
    own = own[own["hitter"] == player]
    return pp._frequency_table(own, RALLY_CONTEXT, "direction", min_samples)


def _defender(shots: pd.DataFrame) -> np.ndarray:
    """Nom du joueur qui SUBIT chaque coup (l'autre que le frappeur)."""
    return np.where(
        shots["hitter"].to_numpy() == shots["server_name"].to_numpy(),
        shots["returner_name"].to_numpy(),
        shots["server_name"].to_numpy(),
    )


def _rally_defense_table(faced: pd.DataFrame) -> pd.DataFrame:
    """Agrège P(le défenseur gagne | bande × direction subie) sur des coups subis."""
    cols = RALLY_CONTEXT + ["direction", "n", "win_rate"]
    if len(faced) == 0:
        return pd.DataFrame(columns=cols)
    faced = faced.assign(defender_won=1.0 - faced["striker_won"])
    g = (
        faced.groupby(RALLY_CONTEXT + ["direction"])["defender_won"]
        .agg(n="size", win_rate="mean")
        .reset_index()
    )
    return g.sort_values(RALLY_CONTEXT + ["win_rate"], ascending=[True, False]).reset_index(drop=True)


def _rally_defense(shots: pd.DataFrame, player: str) -> pd.DataFrame:
    """Force du joueur en défense d'échange : P(il gagne | subit (bande, direction)).

    Miroir de `_return_value` pour l'échange : le « défenseur » est l'adversaire du
    frappeur ; on agrège son taux de victoire selon la bande et la direction subies.
    """
    rally = _rally_shots(shots)
    rally = rally[rally["striker_won"].notna()].copy()
    if len(rally) == 0:
        return _rally_defense_table(rally)
    rally["defender"] = _defender(rally)
    faced = rally[(rally["defender"] == player) & (rally["hitter"] != player)]
    return _rally_defense_table(faced)


def _rally_defense_population(shots: pd.DataFrame) -> pd.DataFrame:
    """Défense d'échange de la POPULATION (tous défenseurs), pour le dé-biais structurel."""
    rally = _rally_shots(shots)
    rally = rally[rally["striker_won"].notna()].copy()
    return _rally_defense_table(rally)


def _off_def_profile(shots: pd.DataFrame, player: str) -> pd.DataFrame:
    """Distribution de l'axe offensif/défensif des coups d'échange du joueur (J24)."""
    own = shots[(shots["shot_index"] >= 2) & (shots["hitter"] == player)]
    own = own[own["off_def_band"].notna()]
    cols = ["off_def_band", "n", "freq"]
    if len(own) == 0:
        return pd.DataFrame(columns=cols)
    g = own.groupby("off_def_band").size().reset_index(name="n")
    g["freq"] = g["n"] / g["n"].sum()
    return g.sort_values("n", ascending=False).reset_index(drop=True)


def _pressure_profile(
    player: str,
    references: MatchupReferences,
    points: pd.DataFrame,
    threshold: float = sq.SUPPORT_THRESHOLD,
) -> pd.DataFrame:
    """Shot_IQ (décision) et VACC (exécution) du joueur, normal vs pression.

    La valeur d'action est estimée en EXCLUANT les matchs du joueur (anti-fuite).

    Args:
        player: joueur profilé.
        references: références de population (décisions + policy + coups).
        points: points (pour la détection de pression).
        threshold: seuil de support de `π_p`.

    Returns:
        DataFrame indexé par `high_pressure` (False/True) : n, shot_iq_cost, vacc, sq.
    """
    serve_dec = references.serve_decisions
    player_matches = set(serve_dec.loc[serve_dec["hitter"] == player, "match_id"])
    player_dec = serve_dec[serve_dec["hitter"] == player].copy()
    if len(player_dec) == 0:
        return pd.DataFrame(columns=["high_pressure", "n", "shot_iq_cost", "vacc", "sq"])

    # Modèle de valeur entraîné hors des matchs du joueur (anti-fuite).
    train = serve_dec[~serve_dec["match_id"].isin(player_matches)]
    value_model = av.fit_action_value(
        train, SERVE_CONTEXT, "direction", pp.SERVE_DIR_VOCAB
    )
    policy = pp.fit_policy(player_dec, references.serve_population, alpha=10.0)

    ctx_arr = list(zip(player_dec["serve_side"], player_dec["serve_num"]))
    chosen = player_dec["direction"].to_numpy()
    v_best = np.empty(len(player_dec))
    v_chosen = np.empty(len(player_dec))
    for i, ctx in enumerate(ctx_arr):
        support = sq.policy_support(policy, ctx, threshold, include=chosen[i])
        v_best[i] = max(value_model.value(ctx, a) for a in support)
        v_chosen[i] = value_model.value(ctx, chosen[i])
    y = pd.to_numeric(player_dec["striker_won"], errors="coerce").to_numpy()
    player_dec = player_dec.assign(
        shot_iq=v_best - v_chosen, vacc=y - v_chosen, sq=y - v_best
    )

    # Pression par point (jointure sur match_id, Pt).
    pr = sq.point_pressure(points)
    pr = pr.assign(match_id=points["match_id"].to_numpy(), Pt=points["Pt"].to_numpy())
    player_dec = player_dec.merge(
        pr[["match_id", "Pt", "high_pressure"]], on=["match_id", "Pt"], how="left"
    )
    player_dec["high_pressure"] = player_dec["high_pressure"].fillna(False)

    out = player_dec.groupby("high_pressure").agg(
        n=("sq", "size"),
        shot_iq_cost=("shot_iq", "mean"),
        vacc=("vacc", "mean"),
        sq=("sq", "mean"),
    ).reset_index()
    return out


def build_player_model(
    player: str,
    references: MatchupReferences,
    points: pd.DataFrame,
    matches: pd.DataFrame,
    min_samples: int = 20,
) -> PlayerModel:
    """Construit le `PlayerModel` d'un joueur à partir des références de population.

    Args:
        player: nom canonique du joueur.
        references: références de population (`build_references`).
        points: points couvrant les matchs du joueur (pour pression).
        matches: métadonnées de match.
        min_samples: seuil d'effectif des profils J6.

    Returns:
        `PlayerModel` agrégé.
    """
    shots = references.shots
    own_serves = references.serve_decisions[references.serve_decisions["hitter"] == player]

    serve_policy = pp.fit_policy(own_serves, references.serve_population, alpha=10.0)
    n_returns = int(
        ((shots["shot_index"] == 0) & (shots["returner_name"] == player)).sum()
    )

    return PlayerModel(
        player=player,
        n_serves=int(len(own_serves)),
        n_returns=n_returns,
        serve_profile=pp.serve_direction_profile(shots, player, min_samples),
        serve_policy=serve_policy,
        serve_predictability=_serve_predictability(serve_policy),
        serve_value=_serve_value(own_serves),
        return_value=_return_value(shots, player),
        return_value_pop=_return_value_population(shots),
        pressure_profile=_pressure_profile(player, references, points),
        rally_profile=_rally_profile(shots, player, min_samples=1),
        rally_defense=_rally_defense(shots, player),
        rally_defense_pop=_rally_defense_population(shots),
        palette=pp.palette_profile(shots, player, min_samples=1),
        off_def=_off_def_profile(shots, player),
    )
