"""Analyse des points importants et des effets de pression.

S'appuie sur I(s) (voir `markov.py`) pour identifier les situations à fort enjeu
(break points, fin de set, tie-break) et mesurer la déformation du comportement
des joueurs sous pression (non-iid, Klaassen & Magnus 2001).

I(s) CONTINU vs CATÉGORIES DISCRÈTES (ADR-006). Deux lectures de la pression
cohabitent : les indicateurs binaires lisibles par un coach (`break_point`,
`is_tiebreak`, cf. `shot_quality.point_pressure`) ET l'importance continue I(s)
(`markov.point_importance`), qui ordonne finement TOUS les points. Le seuil
`is_high_importance` n'est PAS arbitraire : c'est un percentile empirique de la
distribution observée (75e par défaut), aligné sur la pratique d'analyse
notationnelle (O'Donoghue 2007 : préférer un contrôle empirique à un seuil fixe).

Aucune duplication du solveur : toute évaluation de I(s) passe par
`markov.point_importance` (mémoïsé). Jalon : J32 — brancher I(s) dans le pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import markov

# Percentile empirique de la distribution de I(s) au-dessus duquel un point est
# jugé "à forte importance". Choisi empiriquement, pas comme un seuil absolu.
HIGH_IMPORTANCE_PERCENTILE = 75.0

# Colonnes de score minimales requises pour évaluer I(s) (cf. markov.IMPORTANCE_KEYS).
_REQUIRED_STATE_COLS = (
    "set1", "set2", "gm1", "gm2", "srv_pts", "ret_pts", "is_tiebreak", "server",
)


def compute_point_importance(
    states: pd.DataFrame,
    p_server: float = markov.DEFAULT_P_SERVER,
    best_of: int = 3,
) -> pd.Series:
    """Évalue I(s) pour chaque état encodé, via `markov.point_importance`.

    N'implémente aucun solveur : délègue entièrement à `markov.point_importance`
    (mémoïsé), garantissant qu'il n'existe qu'une seule source de V(s)/I(s).

    Args:
        states: DataFrame d'états encodés (sortie de `score_parser.encode_states`) ;
            doit contenir les colonnes de `markov.IMPORTANCE_KEYS`.
        p_server: probabilité qu'un joueur tienne un point sur son service (neutre).
        best_of: nombre total de sets (3 ou 5).

    Returns:
        Série `point_importance` (I(s) >= 0) alignée sur l'index de `states`.

    Raises:
        KeyError: si une colonne de score requise manque.
    """
    missing = [c for c in _REQUIRED_STATE_COLS if c not in states.columns]
    if missing:
        raise KeyError(f"Colonnes d'état manquantes pour I(s) : {missing}")

    values = [
        markov.point_importance(row, p_server=p_server, best_of=best_of)
        for _, row in states.iterrows()
    ]
    return pd.Series(values, index=states.index, name="point_importance")


def tag_pressure_points(
    states: pd.DataFrame,
    importance: pd.Series | None = None,
    p_server: float = markov.DEFAULT_P_SERVER,
    best_of: int = 3,
    percentile: float = HIGH_IMPORTANCE_PERCENTILE,
) -> pd.DataFrame:
    """Annote chaque point avec son importance I(s) et le drapeau de forte pression.

    Ajoute `point_importance` (I(s) continu, via `markov.point_importance`) et
    `is_high_importance` (au-dessus du percentile empirique observé, pas d'un
    seuil arbitraire — ADR-006). Les colonnes de pression discrètes déjà
    présentes dans `states` (`break_point`, `is_tiebreak`...) sont conservées.

    Args:
        states: DataFrame d'états encodés (score_parser.encode_states), éventuellement
            déjà enrichi d'indicateurs discrets.
        importance: série I(s) pré-calculée alignée sur `states` ; calculée via
            `compute_point_importance` si None.
        p_server: probabilité de tenue de service neutre (si `importance` calculée ici).
        best_of: nombre total de sets (si `importance` calculée ici).
        percentile: percentile de coupure pour `is_high_importance`.

    Returns:
        Copie de `states` enrichie de `point_importance` (float) et
        `is_high_importance` (bool).
    """
    df = states.copy()
    if importance is None:
        importance = compute_point_importance(states, p_server=p_server, best_of=best_of)
    df["point_importance"] = np.asarray(importance, dtype=float)

    if len(df):
        threshold = float(np.percentile(df["point_importance"], percentile))
        df["is_high_importance"] = df["point_importance"] >= threshold
    else:
        df["is_high_importance"] = pd.Series([], dtype=bool)
    return df


# Métriques de qualité comparées entre terciles d'importance (Shot_IQ / VACC / SQ).
_EFFECT_METRICS = ("shot_iq", "vacc", "sq")

# Étiquettes ordonnées des terciles d'importance.
_TERCILE_LABELS = ("faible", "moyen", "fort")


def pressure_effect(
    points: pd.DataFrame,
    metrics: tuple[str, ...] = _EFFECT_METRICS,
) -> pd.DataFrame:
    """Compare les métriques de qualité moyennes par tercile d'importance I(s).

    Découpe les points en terciles de `point_importance` et agrège la moyenne des
    métriques décisionnelles/d'exécution disponibles (Shot_IQ, VACC, SQ). Sert à
    mesurer la déformation du comportement sous pression (non-iid).

    Args:
        points: DataFrame point-par-point contenant `point_importance` et au moins
            une des colonnes de `metrics`.
        metrics: colonnes de métriques à comparer (celles absentes sont ignorées).

    Returns:
        DataFrame indexé par tercile (`faible`/`moyen`/`fort`) avec la moyenne de
        chaque métrique présente et l'effectif `n`.

    Raises:
        KeyError: si `point_importance` est absent.
    """
    if "point_importance" not in points.columns:
        raise KeyError("colonne 'point_importance' absente : voir tag_pressure_points")

    cols = [m for m in metrics if m in points.columns]
    df = points.copy()

    n_unique = df["point_importance"].nunique()
    if n_unique < 1:
        return pd.DataFrame(columns=[*cols, "n"])

    # Terciles empiriques. `duplicates='drop'` tolère les valeurs I(s) répétées : le
    # nombre EFFECTIF de tranches peut être < 3, donc on code d'abord en entiers puis
    # on nomme selon le nombre réel de tranches (évite un mismatch labels/bords).
    codes = pd.qcut(
        df["point_importance"], q=min(3, n_unique), labels=False, duplicates="drop",
    )
    n_bins = int(codes.max()) + 1 if len(codes) else 0
    names = _TERCILE_LABELS if n_bins == 3 else tuple(f"q{i}" for i in range(n_bins))
    df["importance_tercile"] = codes.map(dict(enumerate(names)))

    grouped = df.groupby("importance_tercile", observed=True)
    agg = grouped[cols].mean() if cols else pd.DataFrame(index=grouped.size().index)
    agg["n"] = grouped.size()
    return agg
