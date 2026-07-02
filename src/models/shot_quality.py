"""Shot Quality : valeur ajoutée d'un coup en probabilité de match.

Cœur différenciant du projet (Chan, Fearing et al. 2021 ; Kovalchik et al. 2020).
La qualité d'un coup décompose à terme :
    SQ_t = Shot_IQ_t + VACC_t
    SQ_t = V(s_{t+1}) - V(s_t)                       (variation de win probability)
    Shot_IQ_t = V(s | a_optimal) - V(s | a_chosen)   (qualité de la décision)
    VACC_t = qualité de l'exécution (placement réel vs intention)

MODÈLE PHASE 0 (données MCP, sans tracking). On articule DEUX niveaux de valeur :
- `V_match(s)` : P(gagner le match | score), chaîne de Markov (J3). Change entre
  points ; sa sensibilité au point courant est l'importance I(s).
- `v_point(t)` : P(le serveur gagne le point courant | état du rallye après le
  coup t). Estimée empiriquement par la position dans l'échange (`RallyValueModel`),
  avec saut terminal vers 0/1 au coup décisif.

La qualité d'un coup en unités de probabilité de match s'écrit alors :
    SQ_t = I(s) · Δv_point(t)
attribuée au frappeur (signe inversé pour le retourneur : positif = favorable au
frappeur). Le coup qui termine le point porte l'essentiel du crédit/blâme.
Propriété : Σ_t Δv_point = issue(0/1) − base, donc Σ_t SQ_t = I(s)·(issue − base).

Le découpage Shot_IQ / VACC nécessite des contrefactuels d'action (policy joueur,
J+) et des coordonnées de balle (Phase 1) : posé ici via `shot_iq`, non estimé.

Voir CLAUDE.md §5.3 et §5.4. Jalon : J4 — Calculer SQ_t sur un match réel.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import encoder, score_parser
from src.models import action_value, importance, markov

# Facteur d'actualisation pour la somme pondérée de Point Quality.
GAMMA = 0.95

# Seuil de probabilité pour qu'une action appartienne au support de π_p.
SUPPORT_THRESHOLD = 0.05


# --------------------------------------------------------------------------
# Opérations atomiques
# --------------------------------------------------------------------------

def shot_quality(v_before: float, v_after: float) -> float:
    """Calcule SQ_t = V(s_{t+1}) - V(s_t) pour un coup.

    Args:
        v_before: win probability avant le coup, V(s_t).
        v_after: win probability après le coup, V(s_{t+1}).

    Returns:
        Variation de win probability attribuée au coup.
    """
    return v_after - v_before


def shot_iq(v_optimal: float, v_chosen: float) -> float:
    """Calcule Shot_IQ_t : coût décisionnel de l'action choisie vs optimale.

    Args:
        v_optimal: valeur de l'action optimale, V(s | a_optimal).
        v_chosen: valeur de l'action effectivement choisie, V(s | a_chosen).

    Returns:
        Shot_IQ_t = V(s | a_optimal) - V(s | a_chosen).
    """
    return v_optimal - v_chosen


def point_quality(v_sequence: list[float], method: str = "peak") -> float:
    """Calcule la Point Quality d'un point à partir de la trajectoire de V.

    Args:
        v_sequence: suite des v(s_t) le long du point, du service à la fin.
        method: "peak" (max v - v0, pic de domination) ou "discounted"
            (somme actualisée des SQ_t : Σ γ^(T-t) · SQ_t).

    Returns:
        Score de qualité du point.

    Raises:
        ValueError: si `method` est inconnu ou `v_sequence` est vide.
    """
    if not v_sequence:
        raise ValueError("v_sequence vide")

    if method == "peak":
        return max(v_sequence) - v_sequence[0]

    if method == "discounted":
        deltas = np.diff(v_sequence)  # SQ_t pour t = 1..T
        horizon = len(deltas)
        weights = np.array([GAMMA ** (horizon - t) for t in range(1, horizon + 1)])
        return float(np.dot(weights, deltas))

    raise ValueError(f"method inconnue : {method!r}")


# --------------------------------------------------------------------------
# Modèle de valeur intra-point (Phase 0 : position dans l'échange)
# --------------------------------------------------------------------------

class RallyValueModel:
    """v_point(t) = P(le serveur gagne le point | l'échange atteint t coups).

    Courbe empirique de la valeur du point selon la position dans l'échange,
    estimée sur un ensemble de points. Sert de référence (baseline) pour la
    trajectoire intra-point ; le saut terminal vers l'issue 0/1 est appliqué
    par `point_value_trajectory`.
    """

    def __init__(self, min_samples: int = 50) -> None:
        """Initialise le modèle.

        Args:
            min_samples: taille d'échantillon minimale par position ; au-delà,
                la dernière valeur stable est prolongée (évite le bruit en
                fin d'échange long).
        """
        self.min_samples = min_samples
        self._curve: list[float] = []  # _curve[t] = P(serveur gagne | n_shots >= t)
        self.base: float = 0.5

    def fit(self, points: pd.DataFrame) -> "RallyValueModel":
        """Estime la courbe de valeur depuis un DataFrame de points.

        Args:
            points: DataFrame point-par-point (colonnes `1st`, `2nd`, `Svr`,
                `PtWinner`).

        Returns:
            Le modèle entraîné (`self`).
        """
        n_shots = np.empty(len(points), dtype=int)
        server_won = np.empty(len(points), dtype=float)
        for k, (_, row) in enumerate(points.iterrows()):
            cls = encoder.classify_point(row.get("1st", ""), row.get("2nd", ""))
            n_shots[k] = cls["n_shots"]
            svr, ptw = row.get("Svr"), row.get("PtWinner")
            server_won[k] = 1.0 if (pd.notna(svr) and pd.notna(ptw) and svr == ptw) else 0.0

        valid = n_shots > 0
        n_shots, server_won = n_shots[valid], server_won[valid]
        self.base = float(server_won.mean()) if len(server_won) else 0.5

        max_t = int(n_shots.max()) if len(n_shots) else 0
        curve = [self.base]  # t = 0 : tous les points
        last = self.base
        for t in range(1, max_t + 1):
            mask = n_shots >= t
            if mask.sum() >= self.min_samples:
                last = float(server_won[mask].mean())
            curve.append(last)
        self._curve = curve
        return self

    def value(self, rally_index: int) -> float:
        """Valeur du point (serveur) après `rally_index` coups joués.

        Args:
            rally_index: nombre de coups joués (0 = avant le service).

        Returns:
            P(le serveur gagne le point) à cette position d'échange.
        """
        if not self._curve:
            return self.base
        idx = min(max(rally_index, 0), len(self._curve) - 1)
        return self._curve[idx]


def point_value_trajectory(
    n_shots: int, server_won: bool, model: RallyValueModel
) -> list[float]:
    """Construit la trajectoire v_point(t) d'un point (perspective serveur).

    Args:
        n_shots: nombre de coups du point (service inclus).
        server_won: True si le serveur a gagné le point.
        model: modèle de valeur intra-point ajusté.

    Returns:
        Liste de longueur `n_shots + 1` : v[0] = base (avant service), v[t] =
        valeur après le coup t pour les coups non terminaux, v[n_shots] = issue
        (1.0 si le serveur gagne, 0.0 sinon).
    """
    if n_shots <= 0:
        return []
    traj = [model.value(t) for t in range(n_shots)]  # t = 0..n_shots-1
    traj.append(1.0 if server_won else 0.0)           # coup terminal
    return traj


# --------------------------------------------------------------------------
# Estimation des paramètres serveur/retour et intégration sur un match
# --------------------------------------------------------------------------

def estimate_serve_return(points: pd.DataFrame) -> tuple[float, float]:
    """Estime (p1_serve, p1_return) de Player1 depuis un ensemble de points.

    Args:
        points: DataFrame point-par-point (colonnes `Svr`, `PtWinner`).

    Returns:
        Couple (P(P1 gagne un point sur son service),
        P(P1 gagne un point sur le service de P2)).
    """
    on_serve = points[points["Svr"] == 1]
    on_return = points[points["Svr"] == 2]
    p1_serve = (on_serve["PtWinner"] == 1).mean() if len(on_serve) else 0.6
    p1_return = (on_return["PtWinner"] == 1).mean() if len(on_return) else 0.4
    return float(p1_serve), float(p1_return)


def _server_params(server: int, p1_serve: float, p1_return: float) -> tuple[float, float]:
    """Retourne (p_serve, p_return) du joueur qui sert (modèle cohérent 2 joueurs)."""
    if server == 1:
        return p1_serve, p1_return
    # P2 sert : p2_serve = 1 - p1_return ; p2_return = 1 - p1_serve.
    return 1.0 - p1_return, 1.0 - p1_serve


def compute_match_sq(
    points: pd.DataFrame,
    p1_serve: float | None = None,
    p1_return: float | None = None,
    model: RallyValueModel | None = None,
    best_of: int = 3,
) -> pd.DataFrame:
    """Calcule SQ_t coup par coup pour un match (ou un ensemble de points).

    Pour chaque point : importance I(s) (Markov, perspective du serveur),
    trajectoire intra-point v_point, puis SQ_t = I(s)·Δv_point attribué au
    frappeur (positif = favorable au frappeur).

    Args:
        points: DataFrame point-par-point d'un match (sortie de `load_points`).
        p1_serve: P(P1 gagne sur son service) ; estimé des points si None.
        p1_return: P(P1 gagne sur le service adverse) ; estimé si None.
        model: modèle de valeur intra-point ; ajusté sur `points` si None.
        best_of: nombre total de sets (3 ou 5).

    Returns:
        DataFrame long (une ligne par coup) : match_id, Pt, shot_index, striker
        (id joueur), shot_type, ending, v_before, v_after, sq_point (Δv serveur),
        importance, sq_match (importance·Δv orienté frappeur).
    """
    if p1_serve is None or p1_return is None:
        p1_serve, p1_return = estimate_serve_return(points)
    if model is None:
        model = RallyValueModel().fit(points)

    rows: list[dict] = []
    for _, row in points.iterrows():
        svr = row.get("Svr")
        ptw = row.get("PtWinner")
        if pd.isna(svr) or pd.isna(ptw):
            continue
        server = int(svr)

        first = row.get("1st", "")
        second = row.get("2nd", "")
        deciding = first if (second or "").strip() == "" else second
        events = encoder.parse_sequence(deciding)
        n_shots = len(events)
        if n_shots == 0:
            continue

        server_won = server == int(ptw)
        state = score_parser.encode_state(row)
        ps, pr = _server_params(server, p1_serve, p1_return)
        importance = markov.compute_I(state, ps, pr, best_of=best_of, perspective=server)

        traj = point_value_trajectory(n_shots, server_won, model)

        for t in range(1, n_shots + 1):
            v_before, v_after = traj[t - 1], traj[t]
            dv = v_after - v_before                      # perspective serveur
            striker = server if t % 2 == 1 else 3 - server
            oriented = dv if striker == server else -dv  # positif = bon pour le frappeur
            event = events[t - 1]
            rows.append(
                {
                    "match_id": row.get("match_id"),
                    "Pt": row.get("Pt"),
                    "shot_index": t,
                    "striker": striker,
                    "shot_type": event.get("shot_type"),
                    "ending": event.get("ending"),
                    "v_before": v_before,
                    "v_after": v_after,
                    "sq_point": dv,
                    "importance": importance,
                    "sq_match": importance * oriented,
                }
            )

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# J9 — Shot_IQ : qualité de la décision (sélection d'action)
# --------------------------------------------------------------------------
#
# Shot_IQ_t = max_{a ∈ support(π_p)} V(a|s) − V(a_chosen|s)
#
# Coût décisionnel d'un coup : écart entre la meilleure action du RÉPERTOIRE du
# joueur (support de sa policy π_p, J7) et l'action effectivement choisie, évalué
# par la valeur d'action de population V(a|s) (J8). Non-négatif par construction
# (a_chosen ∈ support) ; nul si le joueur a choisi la meilleure action disponible.
#
# Deux garde-fous (ADR-001, CLAUDE.md §12) :
#   - SÉLECTION : le max se prend UNIQUEMENT sur le support de π_p (actions
#     plausibles pour ce joueur), jamais sur l'espace d'action théorique.
#   - NON-CIRCULARITÉ : V(a|s) est estimée hors-échantillon (modèle entraîné sur
#     les autres matchs) ; l'issue du coup n'inflige pas sa propre valeur. On le
#     garantit en évaluant chosen ET alternatives avec le MÊME modèle de pli.


def policy_support(
    policy, context: tuple, threshold: float = SUPPORT_THRESHOLD, include: str | None = None
) -> list[str]:
    """Support de π_p dans un contexte : actions jouées avec prob ≥ seuil.

    Args:
        policy: policy joueur (`player_policy.BCPolicy`).
        context: valeurs du contexte, alignées sur `policy.context_cols`.
        threshold: probabilité minimale pour appartenir au support.
        include: action à inclure d'office (typiquement l'action choisie).

    Returns:
        Liste des actions du support (jamais vide si `include` est fourni).
    """
    state = dict(zip(policy.context_cols, context))
    dist = policy.action_distribution(state)
    support = [a for a, p in dist.items() if p >= threshold]
    if include is not None and include not in support:
        support.append(include)
    return support


def shot_iq_from_models(
    value_model: action_value.ActionValueModel,
    policy,
    context: tuple,
    chosen_action: str,
    threshold: float = SUPPORT_THRESHOLD,
) -> float:
    """Calcule Shot_IQ d'un coup à partir de V(a|s) et de π_p.

    Args:
        value_model: modèle de valeur d'action (J8).
        policy: policy joueur π_p (J7).
        context: contexte `s` (aligné sur `policy.context_cols`).
        chosen_action: action réellement jouée.
        threshold: seuil de support de π_p.

    Returns:
        `max_{a ∈ support} V(a|s) − V(a_chosen|s)` (≥ 0).
    """
    support = policy_support(policy, context, threshold, include=chosen_action)
    best = max(value_model.value(context, a) for a in support)
    return shot_iq(best, value_model.value(context, chosen_action))


def compute_shot_iq(
    events: pd.DataFrame,
    policies: dict,
    context_cols: list[str],
    action_col: str,
    actions: tuple[str, ...],
    value_alpha: float = 20.0,
    value_beta: float = 50.0,
    threshold: float = SUPPORT_THRESHOLD,
    n_folds: int = 5,
    seed: int = 42,
    hitter_col: str = "hitter",
) -> pd.DataFrame:
    """Calcule Shot_IQ par coup, hors-échantillon (split par match).

    Pour chaque pli : un `ActionValueModel` est entraîné sur les AUTRES matchs ;
    chaque décision du pli est évaluée avec ce modèle (chosen et alternatives),
    garantissant non-circularité et Shot_IQ ≥ 0. Seules les décisions dont le
    frappeur dispose d'une policy dans `policies` reçoivent un Shot_IQ.

    Args:
        events: décisions de population (contexte + action + `match_id`/`hitter`).
        policies: dict {joueur: `BCPolicy`} fournissant le support π_p par joueur.
        context_cols: colonnes de contexte.
        action_col: colonne d'action.
        actions: vocabulaire d'actions (pour le modèle de valeur).
        value_alpha, value_beta: shrinkage du modèle de valeur (J8).
        threshold: seuil de support de π_p.
        n_folds: nombre de plis (par match).
        seed: graine d'affectation des plis.
        hitter_col: colonne identifiant le frappeur.

    Returns:
        Copie de `events` (index réinitialisé) avec colonnes `value_chosen`,
        `value_best`, `shot_iq` (NaN si le frappeur n'a pas de policy).
    """
    ev = events.reset_index(drop=True).copy()
    n = len(ev)
    shot_iq_col = np.full(n, np.nan)
    v_chosen = np.full(n, np.nan)
    v_best = np.full(n, np.nan)
    if n == 0:
        ev["value_chosen"], ev["value_best"], ev["shot_iq"] = v_chosen, v_best, shot_iq_col
        return ev

    rng = np.random.RandomState(seed)
    mids = np.array(ev["match_id"].dropna().unique(), dtype=object)
    rng.shuffle(mids)
    fold_of = {m: i % n_folds for i, m in enumerate(mids)}
    fold = ev["match_id"].map(fold_of).to_numpy()

    ctx_arrays = [ev[c].to_numpy() for c in context_cols]
    act_arr = ev[action_col].to_numpy()
    hit_arr = ev[hitter_col].to_numpy()

    for k in range(n_folds):
        test_idx = np.where(fold == k)[0]
        if len(test_idx) == 0:
            continue
        model = action_value.fit_action_value(
            ev[fold != k], context_cols, action_col, actions,
            alpha=value_alpha, beta=value_beta,
        )
        for i in test_idx:
            policy = policies.get(hit_arr[i])
            if policy is None:
                continue
            ctx = tuple(arr[i] for arr in ctx_arrays)
            support = policy_support(policy, ctx, threshold, include=act_arr[i])
            best = max(model.value(ctx, a) for a in support)
            chosen = model.value(ctx, act_arr[i])
            v_best[i], v_chosen[i] = best, chosen
            shot_iq_col[i] = best - chosen

    ev["value_chosen"], ev["value_best"], ev["shot_iq"] = v_chosen, v_best, shot_iq_col
    return ev


# --------------------------------------------------------------------------
# J10 — VACC par résidu, décomposition SQ = Shot_IQ + VACC, pression
# --------------------------------------------------------------------------
#
# Décomposition exacte au niveau d'une décision, en probabilité de POINT (échelle
# de V). Pour un coup de valeur d'action V(a|s), de meilleure action V_best(s) et
# d'issue réalisée y ∈ {0,1} (le frappeur gagne le point) :
#
#   SQ_t   = y − V_best(s)                       (issue vs meilleure décision possible)
#   VACC_t = y − V_chosen(s)                      (résidu d'exécution)
#   Shot_IQ_cost_t = V_best(s) − V_chosen(s) ≥ 0  (coût décisionnel, J9)
#
#   ⇒  SQ_t = VACC_t − Shot_IQ_cost_t            (identité exacte)
#      équivalent à SQ_t = Shot_IQ_signé_t + VACC_t avec Shot_IQ_signé = −coût.
#
# VACC est un PROXY-RÉSIDU (ADR-001) : il absorbe aussi le bruit d'estimation de
# V(a|s) et la granularité grossière de l'espace d'action MCP. À présenter comme
# tel. Non-circularité héritée de J8/J9 (V estimée hors-échantillon).


def add_decomposition(scored: pd.DataFrame, target: str = "striker_won") -> pd.DataFrame:
    """Ajoute la décomposition VACC / SQ à des coups notés en Shot_IQ.

    Args:
        scored: sortie de `compute_shot_iq` (colonnes `value_chosen`,
            `value_best`, `shot_iq`) augmentée de l'issue `target`.
        target: colonne d'issue binaire (le frappeur gagne le point).

    Returns:
        Copie de `scored` avec `vacc` (= y − V_chosen) et `sq` (= y − V_best).
        Identité vérifiable : `sq == vacc − shot_iq`.
    """
    df = scored.copy()
    y = pd.to_numeric(df[target], errors="coerce")
    df["vacc"] = y - df["value_chosen"]
    df["sq"] = y - df["value_best"]
    return df


def point_pressure(points: pd.DataFrame) -> pd.DataFrame:
    """Indicateurs de pression par point (break point, tie-break, forte pression).

    La pression est dérivée du score (relatif au serveur, `score_parser`) :
    un break point est un point où le RETOURNEUR peut conclure le jeu ; un
    tie-break est traité comme point de forte pression.

    Args:
        points: DataFrame point-par-point du MCP (colonnes de score).

    Returns:
        DataFrame aligné sur `points` : `break_point`, `is_tiebreak`,
        `high_pressure` (= break point ou tie-break), booléens, ET
        `point_importance` (I(s) continu, via `importance`/`markov`, J32).
        Les colonnes discrètes sont inchangées : `point_importance` s'ajoute
        en PLUS, il ne les remplace pas.
    """
    states = score_parser.encode_states(points)
    srv = pd.to_numeric(states["srv_pts"], errors="coerce")
    ret = pd.to_numeric(states["ret_pts"], errors="coerce")
    tb = states["is_tiebreak"].astype(bool)
    # Break point : retourneur à un point du jeu (Ad-Out, ou 40 contre < 40).
    bp = (~tb) & ((ret == 4) | ((ret == 3) & (srv < 3)))
    # Importance continue I(s), en complément des drapeaux discrets (ADR-006).
    imp = importance.compute_point_importance(states)
    return pd.DataFrame(
        {
            "break_point": bp.to_numpy(),
            "is_tiebreak": tb.to_numpy(),
            "high_pressure": (bp | tb).to_numpy(),
            "point_importance": imp.to_numpy(),
        },
        index=points.index,
    )
