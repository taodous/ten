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

import math
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

from src.models import action_value as av
from src.models.player_model import PlayerModel


def _returner_baseline(model: PlayerModel) -> float:
    """Taux de retour global d'un joueur (moyenne pondérée par cellule type × direction)."""
    rv = model.return_value
    if len(rv) == 0 or rv["n"].sum() == 0:
        return float("nan")
    return float((rv["win_rate"] * rv["n"]).sum() / rv["n"].sum())


# Contexte de retour = côté × balle (aligné sur `player_model.RETURN_CONTEXT`).
RETURN_CONTEXT = ["serve_side", "serve_num"]
# Contexte d'échange = bande off/déf (aligné sur `player_model.RALLY_CONTEXT`).
RALLY_CONTEXT = ["off_def_band"]
# Seuil plancher par défaut d'une assertion AFFICHÉE. Garantit une demi-largeur
# d'IC de Wilson d'au plus ≈±14.4 pts à 90% de confiance dans le régime de
# win_rate observé (0.30-0.70) — dérivé, pas choisi à vue (ADR-005 §3, J36).
DEFAULT_FLOOR = 30
# Niveau de confiance par défaut de l'intervalle de Wilson (J34, ADR-005 §2/§3).
DEFAULT_CONFIDENCE = 0.90
# Nombre de tirages bootstrap par défaut pour l'IC de l'edge (J35, Efron 1979 §2).
DEFAULT_N_BOOT = 1000
# Graine par défaut du bootstrap (reproductibilité).
DEFAULT_BOOT_SEED = 42

# Colonnes génériques d'une assertion (un axe quelconque : service ou échange).
_AXIS_COLS = [
    "block", "axis", "context", "attacker", "defender", "direction", "freq",
    "value_win_rate", "value_win_rate_lo", "value_win_rate_hi",
    "value_baseline", "value_baseline_lo", "value_baseline_hi",
    "pop_edge", "edge", "edge_lo", "edge_hi", "edge_significant",
    "impact", "n_action", "n_value", "below_floor",
]


def wilson_interval(k: int, n: int, confidence: float = DEFAULT_CONFIDENCE) -> tuple[float, float]:
    """Intervalle de confiance de Wilson pour une proportion `k / n` (J34).

    Référence standard pour une proportion — plus fiable que l'approximation
    normale classique quand `n` est petit ou la proportion proche de 0/1,
    exactement le régime des cellules matchup (30 à quelques centaines de
    points). Réf. Wilson (1927), `docs/MATH_RIGOR.md` §2.

    Args:
        k: nombre de succès observés (0 <= k <= n).
        n: taille d'échantillon.
        confidence: niveau de confiance visé (ex. 0.90 = IC à 90%).

    Returns:
        Couple (borne basse, borne haute) dans [0, 1]. `(nan, nan)` si `n <= 0`.
    """
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


@dataclass
class _EdgeShrinkage:
    """Ancres et forces de shrinkage pour bootstrapper `edge` sur des valeurs
    RÉGULARISÉES plutôt que sur des ratios bruts `k/n` (J39, ADR-007 §1).

    Chacune des 4 proportions de `edge` passe par le même shrinkage empirique que
    `V(a|s)` (`ActionValueModel`, J37) : une cellule est tirée vers la moyenne de
    son contexte (force `alpha`), un contexte vers la moyenne globale (force
    `beta`). Les ancres (moyennes de contexte/globales) sont estimées sur des
    échantillons bien plus grands que la cellule ; on les traite comme fixes dans
    le bootstrap (plug-in empirique de Bayes), seule la cellule ré-échantillonnée
    porte la variance — c'est là que le shrinkage la réduit (dénominateur `n+α`).

    Deux régimes d'ancrage (J39 puis J40) :
      - `mode="self"` (J39) : `win`→moyenne de contexte du JOUEUR, `base`→moyenne
        globale du joueur ; idem côté population. Chaque camp régularisé vers ses
        propres moyennes → le dé-biais structurel devient APPROXIMATIF (la cellule
        joueur, plus petite, est tirée plus fort que la cellule population).
      - `mode="pop"` (J40) : le JOUEUR est ancré vers la POPULATION (`win`→`pop_win`,
        `base`→`pop_base`) et la population est traitée comme référence FIXE
        (`resample_pop=False`, non ré-échantillonnée). Un motif purement structurel
        (joueur = population) s'annule alors EXACTEMENT, à chaque tirage bootstrap
        comme au point : `win_s = (n·pop_win + α·pop_win)/(n+α) = pop_win`.

    Attributes:
        alpha: force cellule → ancre (s'applique à `win` et `pop_win`).
        beta: force contexte → ancre (s'applique à `base` et `pop_base`).
        win_anchor: cible de `win` (moyenne de contexte du joueur en "self",
            `pop_win` en "pop").
        base_anchor: cible de `base` (moyenne globale du joueur en "self",
            `pop_base` en "pop").
        pop_win_anchor: cible de `pop_win` (moyenne de contexte population).
        pop_base_anchor: cible de `pop_base` (moyenne globale population).
        resample_pop: si False (mode "pop"), les termes population NE sont PAS
            ré-échantillonnés ni régularisés dans le bootstrap : ils restent fixés
            à leur valeur brute (référence de grande taille, faible variance), ce
            qui rend l'annulation structurelle exacte tirage par tirage.
    """

    alpha: float
    beta: float
    win_anchor: float
    base_anchor: float
    pop_win_anchor: float
    pop_base_anchor: float
    resample_pop: bool = True


def bootstrap_edge_ci(
    win: float, n_value: int,
    base: float, base_n: int,
    pop_win: float, pop_n: int,
    pop_base: float, pop_base_n: int,
    confidence: float = DEFAULT_CONFIDENCE,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
    shrink: "_EdgeShrinkage | None" = None,
) -> tuple[float, float]:
    """IC bootstrap (percentile) sur `edge = (win − base) − (pop_win − pop_base)` (J35).

    `edge` est une différence-de-différences de 4 proportions indépendantes
    (cf. `_confront_axis`). Chaque proportion est ré-échantillonnée `n_boot`
    fois avec remise ; pour des issues binaires, rééchantillonner `n` essais
    Bernoulli(p̂) avec remise est DISTRIBUTIONNELLEMENT IDENTIQUE à tirer un
    nombre de succès ~ Binomial(n, p̂) — c'est donc le bootstrap non paramétrique
    exact pour une proportion, pas une approximation. `edge` est recalculé à
    chaque tirage ; l'IC percentile résultant permet de juger si 0 est exclu
    (edge significatif) plutôt que de présenter l'edge comme un avantage certain.

    Shrinkage (J39, ADR-007 §1). Si `shrink` est fourni, chaque proportion
    ré-échantillonnée est RÉGULARISÉE avant de recomposer `edge` :
    `p_shrunk = (k + force·ancre) / (n + force)`, où `k ~ Binomial(n, p̂)`. La
    variance d'une proportion passe alors de `p̂(1−p̂)/n` à `n·p̂(1−p̂)/(n+force)²`,
    soit une réduction d'un facteur `(n/(n+force))²` — c'est la réduction de
    `Var(edge)` visée (`docs/EDGE_RELIABILITY.md` §2). Sans `shrink`, comportement
    d'origine (ratios bruts, J35).

    Réf. : Efron, B. (1979). *Bootstrap methods: Another look at the
    jackknife*. Annals of Statistics, 7(1), 1–26. Efron & Morris (1975) pour le
    shrinkage. `docs/MATH_RIGOR.md` §2, `docs/EDGE_RELIABILITY.md` §2.

    Args:
        win, n_value: taux de victoire défensif BRUT et effectif de la cellule.
        base, base_n: baseline BRUTE du défenseur dans le contexte et effectif total.
        pop_win, pop_n: taux de victoire BRUT de la population dans la cellule et effectif.
        pop_base, pop_base_n: baseline BRUTE de la population dans le contexte et effectif.
        confidence: niveau de confiance visé (ex. 0.90 = IC à 90%).
        n_boot: nombre de tirages bootstrap (≥ 500 recommandé, Efron 1979).
        seed: graine du générateur (reproductibilité).
        shrink: ancres/forces de shrinkage (J39) ; `None` = ratios bruts (J35).

    Returns:
        Couple (borne basse, borne haute) de l'IC percentile sur `edge`.
        `(nan, nan)` si un des effectifs est nul/négatif ou une proportion NaN.
    """
    counts = (n_value, base_n, pop_n, pop_base_n)
    probs = (win, base, pop_win, pop_base)
    if any(n <= 0 for n in counts) or any(math.isnan(p) for p in probs):
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    win_b = rng.binomial(n_value, win, size=n_boot)
    base_b = rng.binomial(base_n, base, size=n_boot)
    pop_win_b = rng.binomial(pop_n, pop_win, size=n_boot)
    pop_base_b = rng.binomial(pop_base_n, pop_base, size=n_boot)
    if shrink is None:
        win_v = win_b / n_value
        base_v = base_b / base_n
        pop_win_v = pop_win_b / pop_n
        pop_base_v = pop_base_b / pop_base_n
    else:
        win_v = (win_b + shrink.alpha * shrink.win_anchor) / (n_value + shrink.alpha)
        base_v = (base_b + shrink.beta * shrink.base_anchor) / (base_n + shrink.beta)
        if shrink.resample_pop:
            pop_win_v = (pop_win_b + shrink.alpha * shrink.pop_win_anchor) / (pop_n + shrink.alpha)
            pop_base_v = (pop_base_b + shrink.beta * shrink.pop_base_anchor) / (pop_base_n + shrink.beta)
        else:
            # Mode "pop" (J40) : population = référence fixe (non ré-échantillonnée)
            # → l'annulation structurelle (`win` ancré vers `pop_win`) est exacte.
            pop_win_v = pop_win
            pop_base_v = pop_base
    edge_b = (win_v - base_v) - (pop_win_v - pop_base_v)
    alpha = 1 - confidence
    lo, hi = np.percentile(edge_b, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _baseline_by_context(rv: pd.DataFrame, ctx_cols: list[str]) -> dict:
    """Taux de victoire défensif moyen par contexte (+ effectif total), pondéré.

    La référence est prise par contexte COMPLET pour que l'avantage d'une direction
    soit comparé à la moyenne du même contexte (sinon un défenseur globalement
    meilleur dans un contexte biaiserait toutes ses cellules). L'effectif total
    est renvoyé pour permettre un IC de Wilson sur cette moyenne agrégée (J34) —
    approximation : la moyenne pondérée sur plusieurs directions est traitée comme
    une proportion `k/n` de taille `n` = effectif total du contexte.

    Args:
        rv: table de défense (ctx_cols + direction, n, win_rate).
        ctx_cols: colonnes du contexte.

    Returns:
        Dict (tuple de contexte) -> (taux de victoire défensif moyen, n total).
    """
    out = {}
    if len(rv) == 0:
        return out
    for ctx, grp in rv.groupby(ctx_cols):
        tot = float(grp["n"].sum())
        mean = float((grp["win_rate"] * grp["n"]).sum() / tot) if tot > 0 else float("nan")
        out[(ctx,) if not isinstance(ctx, tuple) else ctx] = (mean, tot)
    return out


def _edge_and_shrink(
    mode: str, ctx: tuple, direction: str,
    win: float, n_value: int, base: float, base_n: int,
    pop_win: float, pop_base_mean: float, has_pop: bool,
    player_av: "av.ActionValueModel", pop_av: "av.ActionValueModel | None",
) -> tuple:
    """Régularise les 4 proportions de `edge` + prépare l'objet de shrinkage bootstrap.

    Deux régimes (cf. `_EdgeShrinkage`) :
      - "self" (J39) : chaque camp tiré vers SES propres moyennes (contexte via
        `player_av`/`pop_av`, puis global). Dé-biais structurel approximatif.
      - "pop"  (J40) : le JOUEUR est tiré vers la POPULATION (`win`→`pop_win`,
        `base`→`pop_base`), population = référence FIXE. Un motif structurel
        (joueur = population) donne alors `edge = 0` EXACTEMENT au point, et un IC
        bootstrap centré sur 0 (`resample_pop=False`).

    Returns:
        `(win_s, base_s, pop_win_s, pop_base_s, pop_edge, edge, shrink)`.
    """
    alpha, beta = player_av.alpha, player_av.beta
    if mode == "pop":
        win_s = (win * n_value + alpha * pop_win) / (n_value + alpha) if has_pop else win
        base_s = (
            (base * base_n + beta * pop_base_mean) / (base_n + beta)
            if has_pop and base_n > 0 and not math.isnan(base) and not math.isnan(pop_base_mean)
            else base
        )
        pop_win_s, pop_base_s = pop_win, pop_base_mean      # référence brute (fixe)
        pop_edge = (pop_win_s - pop_base_s) if has_pop else np.nan
        edge = (win_s - base_s) - pop_edge if has_pop else np.nan
        shrink = _EdgeShrinkage(
            alpha=alpha, beta=beta,
            win_anchor=(pop_win if has_pop else base_s),
            base_anchor=(pop_base_mean if has_pop else base_s),
            pop_win_anchor=pop_win, pop_base_anchor=pop_base_mean,
            resample_pop=False,
        )
        return win_s, base_s, pop_win_s, pop_base_s, pop_edge, edge, shrink
    # mode == "self" (J39 courant) — tirage vers les moyennes propres à chaque camp.
    win_s = player_av.value(ctx, direction)
    base_s = player_av.context_mean_.get(ctx, player_av.global_)
    pop_base_s = pop_av.context_mean_.get(ctx, pop_av.global_) if pop_av is not None else np.nan
    if has_pop and pop_av is not None:
        pop_win_s = pop_av.value(ctx, direction)
        pop_edge = pop_win_s - pop_base_s               # dé-biais structurel régularisé
    else:
        pop_win_s, pop_edge = np.nan, np.nan
    edge = (win_s - base_s) - pop_edge                  # avantage PROPRE au matchup (shrinké)
    shrink = _EdgeShrinkage(
        alpha=alpha, beta=beta,
        win_anchor=base_s, base_anchor=player_av.global_,
        pop_win_anchor=pop_base_s,
        pop_base_anchor=(pop_av.global_ if pop_av is not None else np.nan),
    )
    return win_s, base_s, pop_win_s, pop_base_s, pop_edge, edge, shrink


def _confront_axis(
    profile: pd.DataFrame, defense: pd.DataFrame, defense_pop: pd.DataFrame,
    ctx_cols: list[str], attacker: str, defender: str, block: str, axis: str,
    min_action: int, min_value: int, min_freq: float, floor: int,
    confidence: float = DEFAULT_CONFIDENCE,
    n_boot: int = DEFAULT_N_BOOT, boot_seed: int = DEFAULT_BOOT_SEED,
    shrink_mode: str = "pop",
) -> pd.DataFrame:
    """Confronte la TENDANCE d'un attaquant à la FORCE défensive d'un adversaire.

    Cœur générique du moteur (J23) : balaie les directions que `attacker` joue
    assez souvent (≥ `min_freq`) dans chaque contexte, et mesure l'avantage du
    `defender` en DIFFÉRENCE-DE-DIFFÉRENCES à contexte constant `c` :

        edge = (D_joueur(c,dir) − D̄_joueur(c)) − (D_pop(c,dir) − D̄_pop(c))

    où D = taux de victoire défensif. Le contexte complet `c` (côté×balle pour le
    service, bande off/déf pour l'échange) donne à chaque assertion sa propre
    sous-population (anti-doublons, J16). `below_floor` marque les assertions dont
    l'effectif défensif est sous le seuil plancher (à agréger mais NE PAS afficher).

    J39/J40 (ADR-007 §1) : les 4 termes de `edge` sont RÉGULARISÉS (alpha/beta
    calibrés J37) pour réduire `Var(edge)` (composée de 4 variances,
    `docs/EDGE_RELIABILITY.md` §1). Deux régimes via `shrink_mode` (`_EdgeShrinkage`) :
    "self" (J39) tire chaque camp vers ses propres moyennes ; "pop" (J40, défaut)
    ancre le JOUEUR vers la POPULATION et fige celle-ci — un motif purement
    structurel redonne alors `edge = 0` EXACTEMENT (garantie J16 restaurée), sans
    perdre la réduction de variance. `edge` et son IC bootstrap
    (`bootstrap_edge_ci(..., shrink=...)`) reposent sur ces valeurs shrinkées ;
    `value_win_rate`/`value_baseline` et leurs IC de Wilson restent les ratios
    BRUTS observés (affichage inchangé, J34/J38).

    Args:
        profile: tendance de l'attaquant (ctx_cols + direction, n, n_group, freq).
        defense: force défensive du défenseur (ctx_cols + direction, n, win_rate).
        defense_pop: même table sur la population (dé-biais structurel).
        ctx_cols: colonnes de contexte.
        attacker, defender: noms des joueurs.
        block: "exploit" ou "risk". axis: "serve" ou "rally".
        min_action: effectif minimal de la tendance dans le contexte.
        min_value: effectif minimal de la cellule défensive.
        min_freq: fréquence minimale de la direction.
        floor: seuil plancher d'affichage.
        confidence: niveau de confiance de l'IC de Wilson sur `value_win_rate`/
            `value_baseline` (J34, `wilson_interval`) ET de l'IC bootstrap sur
            `edge` (J35, `bootstrap_edge_ci`).
        n_boot, boot_seed: paramètres du bootstrap sur `edge` (J35).
        shrink_mode: "pop" (défaut, J40) ou "self" (J39) — cf. `_EdgeShrinkage`.

    Returns:
        DataFrame `_AXIS_COLS` (dont `value_win_rate_lo/hi`, `value_baseline_lo/hi`
        (IC de Wilson) et `edge_lo/hi`, `edge_significant` (IC bootstrap, J35)),
        trié par `impact` décroissant.
    """
    if len(profile) == 0 or len(defense) == 0:
        return pd.DataFrame(columns=_AXIS_COLS)
    def_by_cell = defense.set_index(ctx_cols + ["direction"])
    pop_by_cell = defense_pop.set_index(ctx_cols + ["direction"]) if len(defense_pop) else None
    player_base = _baseline_by_context(defense, ctx_cols)
    pop_base = _baseline_by_context(defense_pop, ctx_cols)

    # J39 — shrinkage des 4 proportions de `edge` via le MÊME estimateur que
    # V(a|s) (`ActionValueModel`, alpha/beta calibrés J37) : `win`/`pop_win` sont
    # tirés vers la moyenne de leur contexte, `base`/`pop_base` (= moyennes de
    # contexte) vers la moyenne globale. On alimente le modèle directement avec
    # les cellules pré-agrégées (`fit_cells`). Les ratios bruts restent affichés
    # (value_win_rate/value_baseline + IC de Wilson, J34/J38) ; seul `edge` — et
    # son IC bootstrap — passe désormais par les valeurs régularisées (ADR-007 §1).
    actions = tuple(sorted(set(defense["direction"].dropna())))
    player_av = av.ActionValueModel(ctx_cols, "direction", actions).fit_cells(defense)
    pop_av = (
        av.ActionValueModel(ctx_cols, "direction", actions).fit_cells(defense_pop)
        if pop_by_cell is not None else None
    )

    rows = []
    for _, sp in profile.iterrows():
        ctx = tuple(sp[c] for c in ctx_cols)
        direction = sp["direction"]
        n_grp, n_dir, freq = int(sp["n_group"]), int(sp["n"]), float(sp["freq"])
        cell = ctx + (direction,)
        if n_grp < min_action or freq < min_freq or cell not in def_by_cell.index:
            continue
        drow = def_by_cell.loc[cell]
        n_value = int(drow["n"])
        if n_value < min_value:
            continue
        win = float(drow["win_rate"])                  # brut (affichage + tirage bootstrap)
        base, base_n = player_base.get(ctx, (np.nan, 0))
        pop_win, pop_n = np.nan, 0
        pop_base_mean, pop_base_n = pop_base.get(ctx, (np.nan, 0))
        has_pop = pop_by_cell is not None and cell in pop_by_cell.index
        if has_pop:
            pop_win = float(pop_by_cell.loc[cell, "win_rate"])
            pop_n = int(pop_by_cell.loc[cell, "n"])
        win_s, base_s, pop_win_s, pop_base_s, pop_edge, edge, shrink = _edge_and_shrink(
            shrink_mode, ctx, direction, win, n_value, base, int(base_n),
            pop_win, pop_base_mean, has_pop, player_av, pop_av,
        )
        win_lo, win_hi = wilson_interval(round(win * n_value), n_value, confidence)
        if base_n > 0 and not math.isnan(base):
            base_lo, base_hi = wilson_interval(round(base * base_n), int(base_n), confidence)
        else:
            base_lo, base_hi = float("nan"), float("nan")
        edge_lo, edge_hi = bootstrap_edge_ci(
            win, n_value, base, int(base_n), pop_win, pop_n, pop_base_mean, int(pop_base_n),
            confidence, n_boot, boot_seed, shrink=shrink,
        )
        edge_significant = bool(
            not math.isnan(edge_lo) and not math.isnan(edge_hi) and (edge_lo > 0 or edge_hi < 0)
        )
        rows.append(
            {
                "block": block, "axis": axis, "context": "/".join(map(str, ctx)),
                "attacker": attacker, "defender": defender, "direction": direction,
                "freq": freq, "value_win_rate": win,
                "value_win_rate_lo": win_lo, "value_win_rate_hi": win_hi,
                "value_baseline": base,
                "value_baseline_lo": base_lo, "value_baseline_hi": base_hi,
                "pop_edge": pop_edge, "edge": edge,
                "edge_lo": edge_lo, "edge_hi": edge_hi, "edge_significant": edge_significant,
                "impact": freq * edge,
                "n_action": n_dir, "n_value": n_value, "below_floor": n_value < floor,
            }
        )
    df = pd.DataFrame(rows, columns=_AXIS_COLS)
    return df.sort_values("impact", ascending=False).reset_index(drop=True)


# Colonnes héritées des assertions de SERVICE (rétrocompat des blocs existants).
_SERVE_RENAME = {
    "attacker": "server", "defender": "returner", "direction": "serve_direction",
    "freq": "serve_freq", "value_win_rate": "return_win_rate",
    "value_win_rate_lo": "return_win_rate_lo", "value_win_rate_hi": "return_win_rate_hi",
    "value_baseline": "return_baseline",
    "value_baseline_lo": "return_baseline_lo", "value_baseline_hi": "return_baseline_hi",
    "n_action": "n_serve", "n_value": "n_return",
}
_SERVE_COLS = [
    "block", "context", "server", "returner", "serve_direction", "serve_freq",
    "entropy", "return_win_rate", "return_win_rate_lo", "return_win_rate_hi",
    "return_baseline", "return_baseline_lo", "return_baseline_hi",
    "pop_edge", "edge", "edge_lo", "edge_hi", "edge_significant",
    "impact", "n_serve", "n_return", "below_floor",
]


def _confront(
    server: PlayerModel, returner: PlayerModel, block: str,
    min_serve: int, min_return: int, min_freq: float, floor: int = DEFAULT_FLOOR,
    confidence: float = DEFAULT_CONFIDENCE,
    n_boot: int = DEFAULT_N_BOOT, boot_seed: int = DEFAULT_BOOT_SEED,
    shrink_mode: str = "pop",
) -> pd.DataFrame:
    """Confronte les directions de service de `server` à la force de retour de `returner`.

    Enveloppe `_confront_axis` sur l'axe SERVICE et restaure les noms de colonnes
    historiques (rétrocompat des Blocs 2/3 existants) + l'entropie de prévisibilité.
    """
    base = _confront_axis(
        server.serve_profile, returner.return_value, returner.return_value_pop,
        RETURN_CONTEXT, server.player, returner.player, block, "serve",
        min_serve, min_return, min_freq, floor, confidence, n_boot, boot_seed,
        shrink_mode,
    )
    if len(base) == 0:
        return pd.DataFrame(columns=_SERVE_COLS)
    entropy_by_ctx = {
        (r.serve_side, r.serve_num): r.entropy
        for r in server.serve_predictability.itertuples()
    }
    out = base.rename(columns=_SERVE_RENAME)
    out["entropy"] = [
        float(entropy_by_ctx.get(tuple(c.split("/")), np.nan)) for c in out["context"]
    ]
    return out[_SERVE_COLS]


def _confront_rally(
    attacker: PlayerModel, defender: PlayerModel, block: str,
    min_attack: int, min_defense: int, min_freq: float, floor: int = DEFAULT_FLOOR,
    confidence: float = DEFAULT_CONFIDENCE,
    n_boot: int = DEFAULT_N_BOOT, boot_seed: int = DEFAULT_BOOT_SEED,
    shrink_mode: str = "pop",
) -> pd.DataFrame:
    """Confronte la tendance d'ÉCHANGE de `attacker` à la défense d'échange de `defender`.

    Miroir de `_confront` sur l'axe ÉCHANGE (contexte = bande off/déf). Produit des
    assertions génériques (`_AXIS_COLS`) : où l'attaquant joue souvent une direction
    de fond que le défenseur neutralise particulièrement bien (edge > 0).
    """
    return _confront_axis(
        attacker.rally_profile, defender.rally_defense, defender.rally_defense_pop,
        RALLY_CONTEXT, attacker.player, defender.player, block, "rally",
        min_attack, min_defense, min_freq, floor, confidence, n_boot, boot_seed,
        shrink_mode,
    )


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


def displayable(assertions: pd.DataFrame) -> pd.DataFrame:
    """Sous-ensemble AFFICHABLE d'assertions : edge positif ET au-dessus du plancher.

    Une assertion sous plancher (`below_floor`) est conservée pour l'agrégation
    mais jamais affichée dans le rapport (ADR-005 §2).
    """
    if len(assertions) == 0:
        return assertions
    keep = (assertions["edge"] > 0) & (~assertions["below_floor"])
    return assertions[keep].reset_index(drop=True)


@dataclass
class Matchup:
    """Analyse de matchup X vs Y (matériau des Blocs 2 et 3).

    Attributes:
        player_x: joueur préparé.
        player_y: adversaire.
        exploit: zones d'exploitation de SERVICE (Bloc 2) — Y sert, X retourne bien.
        risks: risques de SERVICE (Bloc 3) — X sert, Y retourne bien.
        exploit_rally: zones d'exploitation d'ÉCHANGE (Bloc 2, J23) — Y joue une
            direction de fond que X neutralise bien.
        risks_rally: risques d'ÉCHANGE (Bloc 3, J23) — X joue une direction de fond
            que Y neutralise bien.
        x_pressure: fragilité de X sous pression (décision/exécution).
        y_return_baseline: taux de retour global de Y (capacité à créer la pression).
        floor: seuil plancher d'affichage appliqué aux assertions.
        confidence: niveau de confiance de l'IC de Wilson des assertions (J34).
    """

    player_x: str
    player_y: str
    exploit: pd.DataFrame
    risks: pd.DataFrame
    x_pressure: dict
    y_return_baseline: float
    exploit_rally: pd.DataFrame = field(default_factory=pd.DataFrame)
    risks_rally: pd.DataFrame = field(default_factory=pd.DataFrame)
    floor: int = DEFAULT_FLOOR
    confidence: float = DEFAULT_CONFIDENCE


def build_matchup(
    model_x: PlayerModel,
    model_y: PlayerModel,
    min_serve: int = 20,
    min_return: int = 20,
    min_freq: float = 0.15,
    floor: int = DEFAULT_FLOOR,
    min_rally: int = 20,
    confidence: float = DEFAULT_CONFIDENCE,
    n_boot: int = DEFAULT_N_BOOT,
    boot_seed: int = DEFAULT_BOOT_SEED,
    shrink_mode: str = "pop",
) -> Matchup:
    """Construit l'analyse de matchup complète X vs Y (service ET échange, J23).

    Args:
        model_x: modèle du joueur préparé (X).
        model_y: modèle de l'adversaire (Y).
        min_serve: effectif minimal de services par contexte.
        min_return: effectif minimal de retours par direction.
        min_freq: fréquence minimale d'une direction.
        floor: seuil plancher d'AFFICHAGE des assertions (ADR-005 §2).
        min_rally: effectif minimal de coups de fond (tendance et défense).
        confidence: niveau de confiance de l'IC de Wilson sur chaque
            `value_win_rate`/`value_baseline` affiché (J34) ET de l'IC
            bootstrap sur chaque `edge` (J35).
        n_boot: nombre de tirages bootstrap sur `edge` (J35).
        boot_seed: graine du bootstrap (reproductibilité).
        shrink_mode: régime de shrinkage des proportions de `edge` (J39/J40).
            "self" (défaut) tire chaque camp vers ses propres moyennes ;
            "pop" tire le joueur vers la population (dé-biais structurel exact),
            population traitée comme référence fixe. Cf. `_EdgeShrinkage`.

    Returns:
        `Matchup` : zones d'exploitation et risques de SERVICE et d'ÉCHANGE,
        fragilité de X sous pression et capacité de retour de Y.
    """
    exploit = _confront(model_y, model_x, "exploit", min_serve, min_return, min_freq, floor, confidence, n_boot, boot_seed, shrink_mode)
    risks = _confront(model_x, model_y, "risk", min_serve, min_return, min_freq, floor, confidence, n_boot, boot_seed, shrink_mode)
    exploit_rally = _confront_rally(model_y, model_x, "exploit", min_rally, min_rally, min_freq, floor, confidence, n_boot, boot_seed, shrink_mode)
    risks_rally = _confront_rally(model_x, model_y, "risk", min_rally, min_rally, min_freq, floor, confidence, n_boot, boot_seed, shrink_mode)
    return Matchup(
        player_x=model_x.player,
        player_y=model_y.player,
        exploit=exploit,
        risks=risks,
        exploit_rally=exploit_rally,
        risks_rally=risks_rally,
        x_pressure=_pressure_fragility(model_x),
        y_return_baseline=_returner_baseline(model_y),
        floor=floor,
        confidence=confidence,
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
