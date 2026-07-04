"""Joueur idéal π*(a | s) — référence de décision par situation (V2, ADR-008 §2.1).

Le **joueur idéal** n'est ni le joueur au meilleur bilan, ni une compilation brute
des tendances les plus gagnantes : c'est une POLITIQUE DE RÉFÉRENCE `π*(a | s)`
qui, dans chaque contexte `s`, concentre sa masse sur les actions de plus haute
valeur `V(a | s)` — la valeur d'action déjà estimée, shrinkée et anti-fuite de la
V1 (`ActionValueModel`, J8/J19/J37). On NE crée PAS de nouvel estimateur de valeur :
π* se pose PAR-DESSUS `V(a | s)`.

    π*(· | s) = softmax_a ( V(a | s) / τ )   restreint au support observé en population

Trois garde-fous héritent directement d'ADR-008 §4 (piège Newton & Aslam 2006 —
l'idéal « dur » d'un MDP exploite le bruit d'échantillonnage et devient irréaliste) :

  - **Ancré sur `V(a | s)` shrinké**, jamais sur un comptage brut `k/n` par cellule
    (le shrinkage J37 coupe l'exploitation du bruit à la source) ;
  - **Restreint au support de population** dans `s` : π* ne peut choisir qu'une action
    réellement jouée par des pros dans ce contexte — jamais d'action fantôme ;
  - **Adouci par τ fini** (défaut, `DEFAULT_TAU`) : π* reste une distribution plausible
    (dans l'enveloppe des politiques réelles), pas un dirac sur l'action la plus
    flatteuse du bruit. `τ→0` redonne l'idéal « dur » (argmax sur support).

RÉFÉRENCE FIXE (ADR-008 §5). Comme `MatchupReferences` (J11) et l'ancrage population
figé (J40), π* est précalculé UNE SEULE FOIS sur le pool complet et traité comme
référence immuable : jamais ré-estimé par matchup (sinon on ré-injecte la variance
d'`edge` que J40 vient de retirer). L'objet produit est sérialisable/réutilisable.

Jalon : J41 — Politique idéale π*.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from src.models.action_value import ActionValueModel, _as_tuple

# Température par défaut de l'idéal adouci. Le softmax `V/τ` ne sépare deux actions
# différant de ΔV en valeur que si `ΔV/τ ~ O(1)` : τ doit donc être à l'ÉCHELLE des
# écarts de valeur intra-contexte. Sur les données réelles de service (J43), ces
# écarts sont ténus (~0.02–0.05 : les directions de service se valent presque) ; un τ
# trop grand (0.1) aplatit le signal au point que V(π*) passe SOUS la valeur de la
# politique de population — π* n'est alors plus un « idéal ». τ = 0.03, calé sur
# l'échelle des écarts observés, place V(π*) DANS l'enveloppe des politiques réelles
# (au-dessus de la population, sous le plafond dur) — critère de réalisme ADR-008
# §6.1, sans dirac (garde-fou Newton & Aslam §4). Reste paramétrable / re-calibrable
# au notebook (J43). NB : `gap*` (J42) est INDÉPENDANT de τ (il compare au plafond
# dur) — la fiche de failles ne dépend donc pas de ce réglage ; seul l'affichage de
# π* en dépend.
DEFAULT_TAU = 0.03

# Seuil plancher d'une cellule de gap (identique à la V1, `sequences.DEFAULT_FLOOR`) :
# n≥30 borne la demi-largeur de l'IC de Wilson à ≈±14.4 pts (ADR-005 §3, J36). On le
# redéclare ici pour ne pas importer `sequences` au chargement (chaîne d'imports V1).
DEFAULT_FLOOR = 30

# Paramètres d'IC bootstrap (mêmes valeurs que `matchup.engine`, J34/J35) : IC à 90%,
# 1000 tirages, graine fixe. Redéclarés localement pour ne pas importer `engine`.
DEFAULT_CONFIDENCE = 0.90
DEFAULT_N_BOOT = 1000
DEFAULT_BOOT_SEED = 42


def population_support(
    events: pd.DataFrame,
    context_cols: list[str],
    action_col: str,
    actions: Iterable[str] | None = None,
) -> dict[tuple, set]:
    """Support de population : actions RÉELLEMENT observées dans chaque contexte.

    Extrait, pour chaque contexte `s` présent dans `events`, l'ensemble des actions
    jouées au moins une fois (intersecté au vocabulaire `actions` si fourni). C'est
    ce support qui restreint π* : aucune action jamais vue en population dans `s` ne
    peut recevoir de masse (ADR-008 §4).

    Args:
        events: décisions de population (contexte + action), p. ex. `serve_decisions`
            ou `rally_value_events`.
        context_cols: colonnes définissant le contexte `s`.
        action_col: colonne de l'action.
        actions: vocabulaire d'actions autorisé (les actions hors vocabulaire sont
            ignorées) ; si None, toutes les actions observées sont conservées.

    Returns:
        Dict {contexte (tuple) -> set d'actions observées}.
    """
    vocab = set(actions) if actions is not None else None
    sub = events[context_cols + [action_col]].dropna(subset=[action_col])
    support: dict[tuple, set] = {}
    for key, series in sub.groupby(context_cols, dropna=False)[action_col]:
        ctx = _as_tuple(key)
        obs = {a for a in series.unique() if vocab is None or a in vocab}
        if obs:
            support[ctx] = obs
    return support


def _softmax_on_support(values: np.ndarray, mask: np.ndarray, tau: float) -> np.ndarray:
    """Softmax de `values / τ` restreint aux actions du support (`mask` True).

    Les actions hors support reçoivent une masse strictement nulle. `τ→0` (ou
    `τ<=0`) donne l'argmax « dur » sur le support (idéal MDP) ; `τ` grand tend vers
    l'uniforme sur le support. Numériquement stabilisé (soustraction du max).

    Args:
        values: vecteur V(a | s) pour toutes les actions du vocabulaire.
        mask: booléens alignés — True = action dans le support de population.
        tau: température (>= 0).

    Returns:
        Distribution de probabilité sur le vocabulaire complet (somme 1, ≥ 0),
        nulle hors support.
    """
    p = np.zeros(len(values), dtype=float)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return p  # aucun support : distribution vide (contexte à ignorer)
    v = values[idx]
    if tau <= 0:
        # Idéal « dur » : masse répartie sur les argmax (gère les ex æquo).
        best = v == v.max()
        p[idx[best]] = 1.0 / int(best.sum())
        return p
    logits = v / tau
    logits -= logits.max()
    w = np.exp(logits)
    p[idx] = w / w.sum()
    return p


class IdealPolicy:
    """Politique idéale π*(a | s) = softmax(V(a | s) / τ) sur support de population.

    Posée par-dessus un `ActionValueModel` (V1), précalculée sur le pool complet et
    traitée comme référence FIXE (ADR-008 §5). Interface volontairement proche de
    `BCPolicy` (`proba_vec`, `action_distribution`) pour être interrogeable partout
    où une politique l'est déjà (service comme échange).

    Attributes:
        context_cols: colonnes de contexte (héritées du modèle de valeur).
        action_col: colonne d'action.
        actions: vocabulaire ordonné d'actions.
        tau: température de l'adoucissement.
        policy_: dict {contexte -> vecteur de probabilités π*(· | s)}.
        support_: dict {contexte -> masque booléen du support de population}.
    """

    def __init__(
        self,
        context_cols: list[str],
        action_col: str,
        actions: Iterable[str],
        tau: float = DEFAULT_TAU,
    ) -> None:
        self.context_cols = list(context_cols)
        self.action_col = action_col
        self.actions = list(actions)
        self.tau = float(tau)
        self._idx = {a: i for i, a in enumerate(self.actions)}
        self.policy_: dict[tuple, np.ndarray] = {}
        self.support_: dict[tuple, np.ndarray] = {}

    def _support_mask(self, obs: Iterable[str]) -> np.ndarray:
        """Masque booléen (aligné sur `actions`) des actions observées `obs`."""
        mask = np.zeros(len(self.actions), dtype=bool)
        for a in obs:
            i = self._idx.get(a)
            if i is not None:
                mask[i] = True
        return mask

    def fit(
        self, value_model: ActionValueModel, support: Mapping[tuple, Iterable[str]]
    ) -> "IdealPolicy":
        """Calcule π*(· | s) pour chaque contexte du support de population.

        Args:
            value_model: modèle de valeur V(a | s) déjà entraîné (shrinké, V1).
            support: dict {contexte -> actions observées en population}, typiquement
                issu de `population_support`.

        Returns:
            La politique idéale entraînée (`self`).
        """
        self.policy_ = {}
        self.support_ = {}
        for ctx, obs in support.items():
            ctx = _as_tuple(ctx)
            mask = self._support_mask(obs)
            if not mask.any():
                continue
            values = value_model.value_vec(ctx)
            self.policy_[ctx] = _softmax_on_support(values, mask, self.tau)
            self.support_[ctx] = mask
        return self

    def contexts(self) -> list[tuple]:
        """Liste des contextes pour lesquels π* est défini (support non vide)."""
        return list(self.policy_.keys())

    def proba_vec(self, context: tuple) -> np.ndarray | None:
        """Vecteur π*(· | s) d'un contexte, ou None si contexte hors support.

        π* n'est défini que sur les contextes observés en population (support
        strict, ADR-008 §4). Le repli hiérarchique d'un contexte non couvert est du
        ressort de `gap*` (J42), pas de π* : on renvoie donc None ici plutôt qu'une
        distribution arbitraire.
        """
        return self.policy_.get(_as_tuple(context))

    def action_distribution(self, state: dict) -> dict | None:
        """Distribution {action: probabilité} de π* dans une situation.

        Args:
            state: dict situationnel contenant au moins les clés `context_cols`.

        Returns:
            Dict {action: probabilité} (somme 1), ou None si le contexte n'a pas
            de support de population.
        """
        vec = self.proba_vec(tuple(state[c] for c in self.context_cols))
        if vec is None:
            return None
        return dict(zip(self.actions, vec))

    def value(self, value_model: ActionValueModel, context: tuple) -> float | None:
        """Valeur de l'idéal dans un contexte : V(π* | s) = Σ_a π*(a | s) · V(a | s).

        C'est la valeur qu'un décideur idéal capte dans `s` — la borne à laquelle
        `gap*` (J42) comparera la politique réelle d'un joueur. Renvoie None si le
        contexte n'a pas de support de population.

        Args:
            value_model: modèle de valeur V(a | s) (le même qu'à `fit`).
            context: valeurs du contexte, alignées sur `context_cols`.
        """
        ctx = _as_tuple(context)
        vec = self.policy_.get(ctx)
        if vec is None:
            return None
        return float(np.dot(vec, value_model.value_vec(ctx)))

    def support_actions(self, context: tuple) -> list[str] | None:
        """Actions du support de population dans un contexte (ou None si aucun)."""
        mask = self.support_.get(_as_tuple(context))
        if mask is None:
            return None
        return [self.actions[i] for i in np.where(mask)[0]]

    def best_value(self, value_model: ActionValueModel, context: tuple) -> float | None:
        """Plafond de valeur atteignable sur le support : max_{a∈support} V(a | s).

        C'est la valeur de l'idéal « dur » (τ→0) et le PLAFOND auquel `gap*` (J42)
        compare la politique réelle d'un joueur — l'analogue au niveau politique du
        `max_a V` de Shot_IQ par coup (ADR-008 §2.2 / §6.4). Contrairement à `value`
        (valeur adoucie de π*, pour le réalisme d'affichage §6.1), `best_value` sert
        de RÉFÉRENCE DU GAP : la comparer à `V(π_P)` garantit `gap* ≥ 0` (§6.2) et
        réconcilie avec le Shot_IQ par coup de la V1.

        Le plafond est calculé avec le `value_model` PASSÉ (pas les valeurs figées à
        `fit`) : l'appelant contrôle ainsi l'anti-fuite (V(a|s) estimé hors des
        matchs du joueur, comme en V1) sans changer le support de population figé.

        Args:
            value_model: modèle de valeur V(a | s) à interroger.
            context: valeurs du contexte, alignées sur `context_cols`.

        Returns:
            `max_{a∈support} V(a | s)`, ou None si le contexte n'a pas de support.
        """
        actions = self.support_actions(context)
        if not actions:
            return None
        ctx = _as_tuple(context)
        return max(value_model.value(ctx, a) for a in actions)


def build_ideal_policy(
    value_model: ActionValueModel,
    references: Mapping[tuple, Iterable[str]] | pd.DataFrame,
    tau: float = DEFAULT_TAU,
) -> IdealPolicy:
    """Construit la politique idéale π* par-dessus un modèle de valeur (J41).

    À précalculer UNE SEULE FOIS sur le pool complet, puis à réutiliser comme
    référence figée (ADR-008 §5) — ne jamais reconstruire par matchup.

    Args:
        value_model: `ActionValueModel` déjà entraîné (V(a | s) shrinké de la V1).
            Fournit le vocabulaire d'actions et les colonnes de contexte.
        references: source du support de population, au choix :
            - un dict {contexte -> actions observées} (p. ex. `population_support`) ;
            - un DataFrame de décisions de population, dont le support est alors
              dérivé via les `context_cols`/`action_col` du modèle de valeur.
        tau: température de l'adoucissement (défaut `DEFAULT_TAU`, cf. module).

    Returns:
        `IdealPolicy` entraînée, interrogeable sur tous les contextes à support.
    """
    if isinstance(references, pd.DataFrame):
        support = population_support(
            references,
            value_model.context_cols,
            value_model.action_col,
            value_model.actions,
        )
    else:
        support = references
    return IdealPolicy(
        value_model.context_cols,
        value_model.action_col,
        tuple(value_model.actions),
        tau,
    ).fit(value_model, support)


# --------------------------------------------------------------------------
# J42 — Écart au joueur idéal gap*(s) = V(π*|s) − V(π_P|s) (ADR-008 §2.2)
# --------------------------------------------------------------------------
#
# gap*_P(s) est la valeur qu'un décideur idéal capterait dans `s` moins celle que P
# capte avec sa politique réelle π_P — un SHOT_IQ agrégé au niveau politique. C'est
# calculable PAR JOUEUR SEUL (sans adversaire) : c'est le diagnostic absolu que la
# V2 ajoute (ADR-008 §2.3, étape A).
#
# NON-CIRCULARITÉ (ADR-008 §6.2). La référence du gap est le PLAFOND sur support
# (`IdealPolicy.best_value`, = max_{a∈support} V), pas la valeur adoucie de π* : cela
# garantit `gap* ≥ 0` partout et `= 0` quand π_P concentre déjà sa masse sur les
# actions de plus haute V — exactement le contrôle de Shot_IQ à J9. La masse de π_P
# HORS support est ignorée (elle ne capte rien vers le plafond atteignable), ce qui
# rend `gap* ≥ 0` rigoureux : V(π_P sur support) = Σ_{a∈support} π_P(a)·V(a) ≤
# plafond·Σπ_P ≤ plafond. π_P étant lissée vers la population, cette masse hors
# support est de toute façon négligeable.
#
# ANTI-FUITE (comme V1). Le `value_model` passé peut être estimé HORS des matchs du
# joueur (cf. `_pressure_profile`, J11) ; le support de π* reste, lui, figé sur le
# pool (ADR-008 §5). Plafond et V(π_P) partagent le MÊME `value_model` → gap cohérent.


def ideal_gap(
    player_policy,
    ideal_policy: IdealPolicy,
    value_model: ActionValueModel,
    context: tuple,
) -> float:
    """Écart à l'idéal `gap*_P(s) = V(π*|s) − V(π_P|s)` dans UN contexte (J42).

    Args:
        player_policy: politique réelle π_P du joueur (`player_policy.BCPolicy`).
        ideal_policy: politique idéale π* (référence figée, J41) — fournit le
            support de population du contexte.
        value_model: modèle de valeur V(a | s) (le même que pour π*, ou une version
            anti-fuite estimée hors des matchs du joueur).
        context: valeurs du contexte, alignées sur les `context_cols`.

    Returns:
        `gap*_P(s) ≥ 0` (0 = P décide déjà quasi optimalement) ; `nan` si le
        contexte n'a pas de support de population dans π*.
    """
    ctx = _as_tuple(context)
    actions = ideal_policy.support_actions(ctx)
    if not actions:
        return float("nan")
    ceiling = max(value_model.value(ctx, a) for a in actions)
    state = dict(zip(player_policy.context_cols, ctx))
    dist = player_policy.action_distribution(state)
    # V(π_P|s) restreint au support (masse hors support -> 0) : garantit gap >= 0.
    v_player = sum(dist.get(a, 0.0) * value_model.value(ctx, a) for a in actions)
    return ceiling - v_player


def gap_contributions(
    decisions: pd.DataFrame,
    ideal_policy: IdealPolicy,
    value_model: ActionValueModel,
    action_col: str = "direction",
) -> pd.DataFrame:
    """Contribution au `gap*` de CHAQUE décision : plafond(s) − V(a_choisie | s) (J42).

    Version PAR COUP du gap (`max_{a∈support} V(a|s) − V(a_choisie|s)`, ≥ 0),
    strictement l'analogue du Shot_IQ par coup de la V1 (J9) mais avec le support de
    POPULATION comme référence au lieu du support propre de π_P. Sert d'entrée à
    l'agrégation par contexte (`aggregate_gaps`) et au test de réconciliation
    descendante avec le Shot_IQ V1 (ADR-008 §6.4).

    Args:
        decisions: décisions du joueur (contextes `ideal_policy.context_cols` +
            `action_col`), p. ex. `serve_value_events`/`rally_value_events`.
        ideal_policy: π* (support de population figé, J41).
        value_model: modèle de valeur V(a | s) (anti-fuite au choix de l'appelant).
        action_col: colonne de l'action choisie.

    Returns:
        Copie de `decisions` avec une colonne `gap` (≥ 0, `nan` si contexte hors
        support de population).
    """
    ctx_cols = ideal_policy.context_cols
    out = decisions.reset_index(drop=True).copy()
    if len(out) == 0:
        return out.assign(gap=pd.Series(dtype=float))
    ceilings: dict[tuple, float] = {}
    gaps = np.full(len(out), np.nan)
    ctx_arrays = [out[c].to_numpy() for c in ctx_cols]
    act_arr = out[action_col].to_numpy()
    for i in range(len(out)):
        ctx = tuple(arr[i] for arr in ctx_arrays)
        if ctx not in ceilings:
            actions = ideal_policy.support_actions(ctx)
            ceilings[ctx] = (
                max(value_model.value(ctx, a) for a in actions) if actions else np.nan
            )
        ceiling = ceilings[ctx]
        if not np.isnan(ceiling):
            gaps[i] = ceiling - value_model.value(ctx, act_arr[i])
    out["gap"] = gaps
    return out


def aggregate_gaps(
    contributions: pd.DataFrame,
    context_cols: list[str],
    split_col: str,
    floor: int = DEFAULT_FLOOR,
    alpha: float = 20.0,
    beta: float = 50.0,
) -> pd.DataFrame:
    """Agrège `gap*` par contexte avec plancher `n≥floor` et repli hiérarchique (J42).

    RÉUTILISE le mécanisme de repli d'ADR-005 (`sequences.hierarchical_sequence_value`,
    J21) sans le réécrire : hiérarchie (context_cols × split_col) → context_cols →
    global, valeur lue au niveau le plus fin dont l'effectif atteint `floor`, lissage
    intra-niveau par `ActionValueModel` (alpha/beta). Une cellule sous plancher est
    marquée `below_floor` (agrégée mais NON affichable, ADR-005 §2).

    Args:
        contributions: sortie de `gap_contributions` (colonne `gap`).
        context_cols: colonnes du contexte intermédiaire du repli.
        split_col: colonne du split le plus fin.
        floor: effectif plancher d'un niveau pour être retenu (défaut `DEFAULT_FLOOR`).
        alpha, beta: forces de lissage (transmises telles quelles).

    Returns:
        DataFrame : context_cols, split_col, n, gap (au niveau retenu),
        context_level ("complet"/"contexte"/"global"), below_floor.
    """
    # Import différé : `sequences` importe `player_policy`/`shot_quality` (chaîne V1).
    from src.models import sequences

    valid = contributions.dropna(subset=["gap"])
    agg = sequences.hierarchical_sequence_value(
        valid, context_cols, split_col, target="gap",
        threshold=floor, alpha=alpha, beta=beta,
    ).rename(columns={"value": "gap"})
    if len(agg) == 0:
        return agg.assign(below_floor=pd.Series(dtype=bool))
    agg["below_floor"] = agg["n"] < floor
    return agg


# --------------------------------------------------------------------------
# J43 — Fiche « failles absolues » d'un joueur (ADR-008 §2.3 étape A, ADR-007 §2)
# --------------------------------------------------------------------------
#
# Livrable AUTONOME (sans adversaire) : la liste des contextes où le joueur décide
# le moins bien dans l'absolu, triée par `gap*` décroissant, chacune sourcée en `n`,
# bornée par un IC bootstrap et annotée robuste/à-confirmer (ADR-007 §2 / J38). Un
# coach lit directement « où ce joueur laisse de la valeur sur la table, quel que
# soit l'adversaire ».


def bootstrap_gap_ci(
    gap_values: np.ndarray,
    confidence: float = DEFAULT_CONFIDENCE,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
) -> tuple[float, float]:
    """IC bootstrap (percentile) sur la MOYENNE des gaps par coup d'un contexte (J43).

    Même principe de bootstrap non paramétrique que `engine.bootstrap_edge_ci` (J35,
    Efron 1979) — ré-échantillonnage avec remise + IC percentile — mais appliqué à la
    moyenne de valeurs de gap CONTINUES (`plafond − V(a_choisie)`, dans [0, 1]) plutôt
    qu'à une différence de proportions binomiales : `bootstrap_edge_ci` supposerait à
    tort des issues de Bernoulli. Sert à juger si une faille `gap*` exclut 0 (robuste)
    ou non (tendance à confirmer, ADR-007 §2).

    Args:
        gap_values: gaps par coup du contexte (sortie `gap_contributions`, sans NaN).
        confidence: niveau de confiance (ex. 0.90 = IC à 90%).
        n_boot: nombre de tirages bootstrap (≥ 500 recommandé).
        seed: graine du générateur (reproductibilité).

    Returns:
        Couple (borne basse, borne haute) de l'IC percentile sur la moyenne du gap.
        `(nan, nan)` si `gap_values` est vide.
    """
    g = np.asarray(gap_values, dtype=float)
    g = g[~np.isnan(g)]
    if len(g) == 0:
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    draws = rng.randint(0, len(g), size=(n_boot, len(g)))
    means = g[draws].mean(axis=1)
    a = 1 - confidence
    lo, hi = np.percentile(means, [100 * a / 2, 100 * (1 - a / 2)])
    return float(lo), float(hi)


# Colonnes de la fiche de failles absolues d'un joueur.
_WEAKNESS_COLS = [
    "context", "n", "gap", "gap_lo", "gap_hi",
    "significant", "below_floor", "robust", "status",
]


def player_weakness_profile(
    player: str,
    decisions: pd.DataFrame,
    ideal_policy: IdealPolicy,
    value_model: ActionValueModel,
    action_col: str = "direction",
    floor: int = DEFAULT_FLOOR,
    confidence: float = DEFAULT_CONFIDENCE,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
    hitter_col: str = "hitter",
) -> pd.DataFrame:
    """Fiche des failles décisionnelles ABSOLUES d'un joueur, triée par `gap*` (J43).

    Diagnostic autonome (sans adversaire) : pour chaque contexte `s`, le `gap*` moyen
    du joueur (valeur laissée sur la table vs l'idéal), son effectif `n`, son IC
    bootstrap, et son statut robuste/à-confirmer. Une faille est ROBUSTE si son IC
    exclut 0 (`gap_lo > 0`) ET si `n ≥ floor` ; sinon c'est une *tendance à confirmer*
    (ADR-007 §2 / J38). Rien n'est masqué ici (contrairement à `displayable`) : le
    statut porte l'information, à charge du rapport (J46) de filtrer.

    Anti-fuite (comme V1) : passer un `value_model` estimé HORS des matchs du joueur
    pour que le plafond et V(a_choisie) ne soient pas contaminés par ses propres
    issues ; le support de π* reste, lui, figé sur le pool (ADR-008 §5).

    Args:
        player: joueur profilé (comparé à `hitter_col`).
        decisions: décisions de population (contextes + `action_col` + `hitter_col`).
        ideal_policy: politique idéale π* (référence figée, J41).
        value_model: modèle de valeur V(a | s) (idéalement anti-fuite pour ce joueur).
        action_col: colonne de l'action choisie.
        floor: effectif plancher au-dessus duquel une faille peut être robuste.
        confidence, n_boot, seed: paramètres de l'IC bootstrap.
        hitter_col: colonne identifiant le frappeur.

    Returns:
        DataFrame `_WEAKNESS_COLS`, une ligne par contexte à support, trié par `gap*`
        décroissant (les failles les plus coûteuses en tête).
    """
    ctx_cols = ideal_policy.context_cols
    player_dec = decisions[decisions[hitter_col] == player]
    contrib = gap_contributions(player_dec, ideal_policy, value_model, action_col)
    contrib = contrib.dropna(subset=["gap"])
    if len(contrib) == 0:
        return pd.DataFrame(columns=_WEAKNESS_COLS)

    rows = []
    for ctx, grp in contrib.groupby(ctx_cols, dropna=False):
        ctx = ctx if isinstance(ctx, tuple) else (ctx,)
        gaps = grp["gap"].to_numpy()
        n = len(gaps)
        gap_lo, gap_hi = bootstrap_gap_ci(gaps, confidence, n_boot, seed)
        below_floor = n < floor
        significant = bool(not math.isnan(gap_lo) and gap_lo > 0)
        robust = bool(significant and not below_floor)
        rows.append(
            {
                "context": "/".join(map(str, ctx)), "n": n,
                "gap": float(np.mean(gaps)), "gap_lo": gap_lo, "gap_hi": gap_hi,
                "significant": significant, "below_floor": below_floor,
                "robust": robust, "status": "robuste" if robust else "à confirmer",
            }
        )
    return (
        pd.DataFrame(rows, columns=_WEAKNESS_COLS)
        .sort_values("gap", ascending=False)
        .reset_index(drop=True)
    )
