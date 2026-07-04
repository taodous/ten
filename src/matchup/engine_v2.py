"""Moteur de matchup V2 — étape A : diagnostic ABSOLU d'un joueur (J44, ADR-008).

La V1 (`engine.py`) confronte X et Y en une seule passe. La V2 sépare le
raisonnement en DEUX étapes (ADR-008 §2.3) :

  A. **Diagnostic absolu** — pour chaque joueur SEUL, ses failles décisionnelles
     dans l'absolu, mesurées par l'écart `gap*(s) = plafond_V(s) − V(π_P|s)` au
     joueur idéal π* (J41/J42). C'est ce que produit ce module (J44).
  B. **Croisement faille × force** — chaque faille de Y est ensuite confrontée à la
     force de X dans le contexte symétrique (J45, à venir).

Ce module N'IMPORTE PAS et NE MODIFIE PAS `engine.py` (V1 gelée, ADR-008 / V2
roadmap) : il s'ajoute par-dessus les briques V2 de `ideal_player.py` (J41→J43),
elles-mêmes posées sur `V(a|s)` de la V1 (J8/J19) — aucun nouvel estimateur.

RÉFÉRENCE FIXE (ADR-008 §5). Comme `MatchupReferences` (J11) et l'ancrage
population figé (J40), la politique idéale π* et son support de population sont
précalculés UNE SEULE FOIS sur le pool complet (`IdealReferences` /
`build_ideal_references`) et traités comme référence immuable — jamais ré-estimés
par matchup (sinon on ré-injecte la variance d'`edge` retirée par J40).

ANTI-FUITE (comme la V1, ADR-001). Le `gap*` d'un joueur est calculé avec un
modèle de valeur entraîné en EXCLUANT ses propres matchs (patron de
`player_model._pressure_profile`) ; seul le support de π* reste figé sur le pool.

RIGUEUR STATISTIQUE (héritée V1/V2). Chaque faille passe par le plancher `n≥30`
et le repli hiérarchique d'ADR-005 (`ideal_player.aggregate_gaps`), et reçoit un
IC bootstrap (`bootstrap_gap_ci`, J43) + un statut robuste / à-confirmer
(ADR-007 §2). Rien n'est masqué ici : le filtrage d'AFFICHAGE est du ressort du
rapport (J46).

ÉTAPE B (J45). `confront_two_stage` croise chaque faille absolue (étape A) avec la
FORCE de l'adversaire dans le contexte symétrique. La « force » réutilisée est
exactement l'`edge` de la V1 (`engine.build_matchup`) — dé-biais population + ancrage
figé (J40) et bootstrap de significativité (J35) INCHANGÉS, donc `edge_significant`
propagé tel quel : par construction, la V2 ne produit pas MOINS de constats robustes
que la V1 (ADR-008 §6.3). Le `gap*` de l'étape A vient RE-PONDÉRER l'impact
(`impact_v2 = gap*_Y(s) × edge`, combinant « Y décide mal ici » ET « X sait punir »,
ADR-008 §2.3) et QUALIFIER chaque zone (`two_stage_robust`), sans jamais assouplir le
filtre de significativité de la V1.

Jalons : J44 — Étape A (diagnostic absolu) ; J45 — Étape B (croisement faille × force).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from src.matchup import engine

from src.models import action_value as av
from src.models import ideal_player as ip
from src.models import player_policy as pp
from src.models.player_model import PlayerModel

# Contexte de décision de service (côté × balle), aligné sur `player_model.SERVE_CONTEXT`.
SERVE_CONTEXT = ["serve_side", "serve_num"]

# Grain d'AGRÉGATION des failles par axe : le contexte auquel J45 croisera la
# force de X. Pour rester compatible avec la défense de X (V1, `engine.RALLY_CONTEXT
# = ["off_def_band"]` et `RETURN_CONTEXT = ["serve_side","serve_num"]`), on ramène
# le `gap*` — mesuré au contexte COMPLET de π* — à ce grain via le repli
# hiérarchique d'ADR-005. `context_cols_agg` est le niveau de repli, `split_col`
# la cellule fine ; `label_cols` définit l'ordre lisible du libellé de contexte.
#
# Service : la cellule fine est le côté, le repli se fait sur la balle (1er/2e) —
# une paire côté clairsemée retombe sur la moyenne du même type de service.
# Échange : la cellule fine est la bande off/déf ; faute d'un contexte
# intermédiaire naturel plus grossier, on replie vers le GLOBAL via une colonne
# constante `_all` (une bande clairsemée retombe alors sur la moyenne de toutes
# les bandes) — hiérarchie dégénérée mais correcte (ADR-005 §2).
_AXIS_SPEC = {
    "serve": {
        "context_cols_agg": ["serve_num"],
        "split_col": "serve_side",
        "label_cols": ["serve_side", "serve_num"],
    },
    "rally": {
        "context_cols_agg": ["_all"],
        "split_col": "off_def_band",
        "label_cols": ["off_def_band"],
    },
}

# Colonnes de la table de diagnostic absolu (union des deux axes).
_DIAGNOSE_COLS = [
    "axis", "context", "context_level", "n", "gap", "gap_lo", "gap_hi",
    "significant", "robust", "status", "below_floor",
]


@dataclass
class IdealReferences:
    """Références idéales figées, précalculées une fois sur le pool (ADR-008 §5).

    Miroir V2 de `MatchupReferences` (J11) : porte la politique idéale π* de chaque
    axe (service et échange) ET les décisions d'échange de population dont le
    diagnostic a besoin (le service est déjà dans `MatchupReferences.serve_decisions`).
    À construire UNE SEULE FOIS via `build_ideal_references`, puis à réutiliser tel
    quel pour tous les matchups — jamais reconstruit par joueur/adversaire.

    Attributes:
        serve_ideal: π* de direction de service (contexte côté × balle, J41).
        rally_ideal: π* de direction d'échange (contexte enrichi J19).
        rally_decisions: décisions d'échange de population (`rally_value_events`),
            source du `gap*` d'échange et du modèle de valeur anti-fuite.
    """

    serve_ideal: ip.IdealPolicy
    rally_ideal: ip.IdealPolicy
    rally_decisions: pd.DataFrame


def build_ideal_references(
    references,
    points: pd.DataFrame | None = None,
    tau: float = ip.DEFAULT_TAU,
) -> IdealReferences:
    """Précalcule les π* de service et d'échange sur le pool (J44, ADR-008 §5).

    À appeler UNE SEULE FOIS : la référence idéale est ensuite figée (comme la
    population). Les valeurs `V(a|s)` de pool servent à FAÇONNER π* ; le `gap*` par
    joueur les recalcule en anti-fuite au moment du diagnostic (cf. `diagnose_absolute`).

    Args:
        references: `MatchupReferences` (J11) — fournit `serve_decisions` et `shots`.
        points: points point-par-point (pour l'importance d'échange, J19) ; si None,
            l'importance vaut "low" partout (cf. `rally_value_events`).
        tau: température de l'adoucissement de π* (défaut `ideal_player.DEFAULT_TAU`).

    Returns:
        `IdealReferences` (π* service + échange + décisions d'échange de pool).
    """
    serve_dec = references.serve_decisions
    serve_value = av.fit_action_value(serve_dec, SERVE_CONTEXT, "direction", pp.SERVE_DIR_VOCAB)
    serve_ideal = ip.build_ideal_policy(serve_value, serve_dec, tau)

    rally_dec = av.rally_value_events(references.shots, points)
    rally_value = av.fit_action_value(rally_dec, av.RALLY_CONTEXT, "direction", pp.RALLY_DIR_VOCAB)
    rally_ideal = ip.build_ideal_policy(rally_value, rally_dec, tau)

    return IdealReferences(
        serve_ideal=serve_ideal, rally_ideal=rally_ideal, rally_decisions=rally_dec
    )


def _diagnose_axis(
    player: str,
    decisions: pd.DataFrame,
    ideal_axis: ip.IdealPolicy,
    axis: str,
    floor: int = ip.DEFAULT_FLOOR,
    confidence: float = ip.DEFAULT_CONFIDENCE,
    n_boot: int = ip.DEFAULT_N_BOOT,
    seed: int = ip.DEFAULT_BOOT_SEED,
) -> pd.DataFrame:
    """Failles absolues d'un joueur sur UN axe (service ou échange), triées par `gap*`.

    Étapes (toutes en réutilisant des briques existantes) :
      1. Modèle de valeur ANTI-FUITE : entraîné hors des matchs de `player`
         (patron `_pressure_profile`) ; le support de π* reste figé sur le pool.
      2. `gap*` PAR COUP du joueur : `ideal_player.gap_contributions` (plafond sur
         support de population − V(action choisie)), au contexte COMPLET de π*.
      3. Agrégation au grain du croisement (`_AXIS_SPEC[axis]`) avec plancher +
         repli hiérarchique : `ideal_player.aggregate_gaps`.
      4. IC bootstrap sur les gaps par coup de chaque cellule (`bootstrap_gap_ci`)
         + statut robuste (IC exclut 0 ET `n≥floor`).

    NB : le point d'estimation `gap` est lu au niveau retenu par le repli (lissé),
    tandis que l'IC porte sur les gaps par coup BRUTS de la cellule fine — cohérent
    là où il compte (une cellule sous plancher n'est jamais `robust`).

    Returns:
        DataFrame `_DIAGNOSE_COLS` (une ligne par cellule du grain d'agrégation),
        vide si le joueur n'a aucune décision exploitable sur l'axe.
    """
    if len(decisions) == 0 or "match_id" not in decisions.columns:
        return pd.DataFrame(columns=_DIAGNOSE_COLS)
    spec = _AXIS_SPEC[axis]
    vocab = tuple(ideal_axis.actions)

    # 1. Anti-fuite : V(a|s) estimé en excluant les matchs du joueur (ADR-001).
    player_matches = set(decisions.loc[decisions["hitter"] == player, "match_id"])
    train = decisions[~decisions["match_id"].isin(player_matches)]
    value_model = av.fit_action_value(train, ideal_axis.context_cols, "direction", vocab)

    player_dec = decisions[decisions["hitter"] == player]
    if len(player_dec) == 0:
        return pd.DataFrame(columns=_DIAGNOSE_COLS)

    # 2. gap* par coup (plafond sur support de population − V(action choisie)).
    contrib = ip.gap_contributions(player_dec, ideal_axis, value_model, "direction")
    contrib = contrib.dropna(subset=["gap"]).copy()
    if len(contrib) == 0:
        return pd.DataFrame(columns=_DIAGNOSE_COLS)

    ctx_cols_agg = spec["context_cols_agg"]
    split_col = spec["split_col"]
    # Colonne constante de repli (échange) : ramène le grain à `split_col` seul.
    for c in ctx_cols_agg:
        if c not in contrib.columns:
            contrib[c] = "all"

    # 3. Plancher + repli hiérarchique (ADR-005, réutilisé tel quel).
    agg = ip.aggregate_gaps(contrib, ctx_cols_agg, split_col, floor=floor)
    if len(agg) == 0:
        return pd.DataFrame(columns=_DIAGNOSE_COLS)

    # 4. IC bootstrap par cellule du grain d'agrégation.
    key_cols = ctx_cols_agg + [split_col]
    ci: dict[tuple, tuple[float, float]] = {}
    for key, grp in contrib.groupby(key_cols, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        ci[key] = ip.bootstrap_gap_ci(grp["gap"].to_numpy(), confidence, n_boot, seed)

    rows = []
    for _, r in agg.iterrows():
        key = tuple(r[c] for c in key_cols)
        lo, hi = ci.get(key, (float("nan"), float("nan")))
        below = bool(r["below_floor"])
        significant = bool(not math.isnan(lo) and lo > 0)
        robust = bool(significant and not below)
        rows.append(
            {
                "axis": axis,
                "context": "/".join(str(r[c]) for c in spec["label_cols"]),
                "context_level": r["context_level"],
                "n": int(r["n"]), "gap": float(r["gap"]),
                "gap_lo": lo, "gap_hi": hi,
                "significant": significant, "robust": robust,
                "status": "robuste" if robust else "à confirmer",
                "below_floor": below,
            }
        )
    out = pd.DataFrame(rows, columns=_DIAGNOSE_COLS)
    for c in ("significant", "robust", "below_floor"):
        out[c] = out[c].astype(bool)                 # dtype bool franc (négation sûre)
    return out.sort_values("gap", ascending=False).reset_index(drop=True)


def diagnose_absolute(
    model_y: PlayerModel,
    ideal_refs: IdealReferences,
    references,
    floor: int = ip.DEFAULT_FLOOR,
    confidence: float = ip.DEFAULT_CONFIDENCE,
    n_boot: int = ip.DEFAULT_N_BOOT,
    seed: int = ip.DEFAULT_BOOT_SEED,
) -> pd.DataFrame:
    """Diagnostic ABSOLU d'un joueur : ses failles décisionnelles, SANS adversaire (J44).

    Étape A du moteur deux-étapes (ADR-008 §2.3). Balaie les DEUX axes — service
    (`references.serve_decisions`) et échange (`ideal_refs.rally_decisions`) — via
    `_diagnose_axis`, concatène les failles et les trie par `gap*` décroissant (les
    plus coûteuses en tête). Seul le modèle de `model_y` est lu : AUCUNE référence à
    un adversaire X n'intervient (c'est le critère de succès du jalon).

    Args:
        model_y: modèle du joueur diagnostiqué (seul `model_y.player` est utilisé).
        ideal_refs: références idéales figées (`build_ideal_references`).
        references: `MatchupReferences` (pour `serve_decisions`).
        floor: plancher d'effectif d'une faille robuste (ADR-005 §3, défaut 30).
        confidence, n_boot, seed: paramètres de l'IC bootstrap (J43).

    Returns:
        DataFrame `_DIAGNOSE_COLS` (service + échange), trié par `gap*` décroissant.
        Vide si le joueur n'a aucune décision exploitable.
    """
    player = model_y.player
    serve = _diagnose_axis(
        player, references.serve_decisions, ideal_refs.serve_ideal, "serve",
        floor, confidence, n_boot, seed,
    )
    rally = _diagnose_axis(
        player, ideal_refs.rally_decisions, ideal_refs.rally_ideal, "rally",
        floor, confidence, n_boot, seed,
    )
    out = pd.concat([serve, rally], ignore_index=True)
    if len(out) == 0:
        return out
    return out.sort_values("gap", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# J45 — Étape B : croisement faille × force de l'adversaire (ADR-008 §2.3)
# --------------------------------------------------------------------------
#
# Chaque assertion V1 porte déjà la FORCE de X dans le contexte symétrique : son
# `edge` = avantage défensif dé-biaisé (win − base) − (pop_win − pop_base), avec
# ancrage population figé (J40) et significativité bootstrap (J35). La V2 ne
# RECALCULE pas cette force — elle la reprend telle quelle (garantie ADR-008 §6.3 :
# pas moins de constats robustes que la V1) et la CROISE avec le `gap*` de l'étape A :
#
#   impact_v2(s, dir) = gap*_Y(s) × edge(s, dir)      (Bloc 2, exploit : Y décide mal
#                                                       ET X sait punir)
#   two_stage_robust  = edge_significant ET gap*_Y(s) robuste
#
# Le Bloc 3 (risques) est le miroir exact : `gap*_X(s)` × force de Y. `edge_significant`
# reste le juge de significativité (jamais assoupli) ; `gap*` ne fait que re-pondérer
# l'impact et qualifier la lecture (une zone où X est fort mais où Y décide DÉJÀ bien,
# `gap*≈0`, n'est pas un vrai levier à deux temps → `two_stage_robust=False`).

# Colonnes ajoutées par le croisement à chaque assertion V1.
_TWO_STAGE_COLS = ["gap_star", "gap_robust", "impact_v2", "two_stage_robust"]


def _attach_gap(assertions: pd.DataFrame, failles: pd.DataFrame, axis: str) -> pd.DataFrame:
    """Greffe le `gap*` du décideur sur des assertions V1 et compose l'impact V2.

    Pour chaque assertion V1 (une ligne par contexte × direction), on retrouve le
    `gap*` absolu du joueur qui DÉCIDE dans ce bloc (Y pour l'exploit, X pour le
    risque) via son contexte `s`, puis on compose `impact_v2 = gap*(s) × edge` et le
    drapeau `two_stage_robust = edge_significant ET gap* robuste`. Le libellé de
    contexte des deux tables coïncide par construction (J44 aligne le grain
    d'agrégation du `gap*` sur celui de la défense V1 : `serve_side/serve_num` pour
    le service, `off_def_band` pour l'échange).

    Args:
        assertions: assertions V1 d'un bloc (exploit/risks, service ou échange),
            avec au moins `context`, `edge`, `edge_significant`.
        failles: sortie de `diagnose_absolute` pour le joueur qui décide (Y ou X).
        axis: "serve" ou "rally" (sélectionne les failles du bon axe).

    Returns:
        Copie des assertions + `_TWO_STAGE_COLS`, triée par `impact_v2` décroissant.
        Une assertion dont le contexte n'a pas de `gap*` diagnostiqué reçoit
        `gap_star=NaN`, `gap_robust=False`, `impact_v2=0` (non exploitable à deux temps).
    """
    out = assertions.copy()
    if len(out) == 0:
        for c in _TWO_STAGE_COLS:
            out[c] = pd.Series(dtype="bool" if "robust" in c else "float")
        return out
    sub = failles[failles["axis"] == axis] if len(failles) else failles
    gap_map = dict(zip(sub["context"], sub["gap"])) if len(sub) else {}
    rob_map = dict(zip(sub["context"], sub["robust"])) if len(sub) else {}
    out["gap_star"] = out["context"].map(gap_map)
    out["gap_robust"] = out["context"].map(rob_map).fillna(False).astype(bool)
    out["impact_v2"] = out["gap_star"].fillna(0.0) * out["edge"]
    out["two_stage_robust"] = out["edge_significant"].astype(bool) & out["gap_robust"]
    return out.sort_values("impact_v2", ascending=False).reset_index(drop=True)


@dataclass
class MatchupV2:
    """Analyse de matchup en DEUX étapes (ADR-008 §2.3), miroir V2 de `engine.Matchup`.

    Porte, en amont, le diagnostic ABSOLU de chaque joueur (`fail_y`/`fail_x`,
    étape A) — lisible sans adversaire — puis les assertions V1 de confrontation
    ENRICHIES du `gap*` correspondant (étape B). Le rapport (J46) affichera d'abord
    la faille absolue, puis pourquoi l'adversaire est bien placé pour l'exploiter.

    Attributes:
        player_x: joueur préparé.
        player_y: adversaire.
        fail_y: failles absolues de Y (`diagnose_absolute`), matière du Bloc 2.
        fail_x: failles absolues de X, matière du Bloc 3.
        exploit / exploit_rally: assertions V1 (Y sert / attaque, X défend) +
            `gap*_Y` (service / échange), triées par `impact_v2`.
        risks / risks_rally: miroir (X sert / attaque, Y défend) + `gap*_X`.
        x_pressure: fragilité de X sous pression (héritée de la V1, pour le Bloc 3).
        y_return_baseline: taux de retour global de Y (capacité à créer la pression).
        floor: plancher d'affichage hérité de la V1.
        confidence: niveau de confiance des IC hérité de la V1.
    """

    player_x: str
    player_y: str
    fail_y: pd.DataFrame
    fail_x: pd.DataFrame
    exploit: pd.DataFrame
    risks: pd.DataFrame
    exploit_rally: pd.DataFrame = field(default_factory=pd.DataFrame)
    risks_rally: pd.DataFrame = field(default_factory=pd.DataFrame)
    x_pressure: dict = field(default_factory=dict)
    y_return_baseline: float = float("nan")
    floor: int = ip.DEFAULT_FLOOR
    confidence: float = ip.DEFAULT_CONFIDENCE


def confront_two_stage(
    model_x: PlayerModel,
    model_y: PlayerModel,
    ideal_refs: IdealReferences,
    references,
    floor: int = ip.DEFAULT_FLOOR,
    min_serve: int = 20,
    min_return: int = 20,
    min_rally: int = 20,
    min_freq: float = 0.15,
    confidence: float = ip.DEFAULT_CONFIDENCE,
    n_boot: int = ip.DEFAULT_N_BOOT,
    seed: int = ip.DEFAULT_BOOT_SEED,
    shrink_mode: str = "pop",
) -> MatchupV2:
    """Matchup en deux étapes X vs Y (étape A diagnostic + étape B croisement, J45).

    1. **Étape A** : `diagnose_absolute` pour Y (failles du Bloc 2) et pour X (Bloc 3).
    2. **Confrontation V1** : `engine.build_matchup` fournit la force défensive
       dé-biaisée (`edge`, `edge_significant`) de chaque camp — réutilisée TELLE QUELLE
       (dé-biais pop J40 + bootstrap J35), ce qui garantit ADR-008 §6.3.
    3. **Étape B** : `_attach_gap` greffe `gap*` et compose `impact_v2` / `two_stage_robust`.

    Args:
        model_x: joueur préparé (X). model_y: adversaire (Y).
        ideal_refs: références idéales figées (`build_ideal_references`).
        references: `MatchupReferences` (décisions de service de population).
        floor, min_freq, confidence, n_boot, seed, shrink_mode: transmis à la V1
            (`build_matchup`) et à `diagnose_absolute` (mêmes garde-fous).

    Returns:
        `MatchupV2` : diagnostics absolus + assertions V1 enrichies du `gap*`.
    """
    v1 = engine.build_matchup(
        model_x, model_y, min_serve=min_serve, min_return=min_return, min_rally=min_rally,
        min_freq=min_freq, floor=floor, confidence=confidence, n_boot=n_boot,
        boot_seed=seed, shrink_mode=shrink_mode,
    )
    fail_y = diagnose_absolute(model_y, ideal_refs, references, floor, confidence, n_boot, seed)
    fail_x = diagnose_absolute(model_x, ideal_refs, references, floor, confidence, n_boot, seed)
    return MatchupV2(
        player_x=model_x.player, player_y=model_y.player,
        fail_y=fail_y, fail_x=fail_x,
        exploit=_attach_gap(v1.exploit, fail_y, "serve"),
        risks=_attach_gap(v1.risks, fail_x, "serve"),
        exploit_rally=_attach_gap(v1.exploit_rally, fail_y, "rally"),
        risks_rally=_attach_gap(v1.risks_rally, fail_x, "rally"),
        x_pressure=v1.x_pressure, y_return_baseline=v1.y_return_baseline,
        floor=floor, confidence=confidence,
    )


def displayable_v2(assertions: pd.DataFrame) -> pd.DataFrame:
    """Assertions V2 affichables : levier à deux temps réel et au-dessus du plancher.

    Miroir de `engine.displayable` (edge positif, hors plancher) DURCI par l'étape A :
    on ne montre qu'une zone où l'adversaire décide effectivement mal (`gap_star > 0`)
    ET où le camp est fort (`edge > 0`), au-dessus du plancher. La significativité fine
    (`two_stage_robust`) reste portée par les colonnes, à l'appréciation du rapport.
    """
    if len(assertions) == 0:
        return assertions
    keep = (
        (assertions["edge"] > 0)
        & (assertions["gap_star"].fillna(0.0) > 0)
        & (~assertions["below_floor"].astype(bool))
    )
    return assertions[keep].reset_index(drop=True)
