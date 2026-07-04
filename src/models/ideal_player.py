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

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from src.models.action_value import ActionValueModel, _as_tuple

# Température par défaut de l'idéal adouci. Les valeurs V(a | s) vivent dans [0, 1]
# et diffèrent typiquement de quelques centièmes entre directions ; τ = 0.1 donne
# un tilt modéré (un écart de 0.05 de valeur pèse un rapport de masse ≈ 1.6), ce qui
# garde π* dans l'enveloppe des politiques réelles plutôt que sur un dirac (critère
# de réalisme ADR-008 §6.1). τ est paramétrable et calibré finement au notebook
# (J43) ; ce défaut est un point de départ raisonnable, pas un optimum figé.
DEFAULT_TAU = 0.1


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
