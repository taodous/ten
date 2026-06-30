"""Séquences tactiques : paires de coups (coup_t -> coup_t+1) valorisées (J20).

ADR-004 §3/§5 : l'unité d'analyse n'est pas le coup isolé (trop bruité) mais la
SÉQUENCE. Fenêtre atomique = paire de coups CONSÉCUTIFS (deux frappeurs qui
alternent). Chaque paire est lue du point de vue d'un JOUEUR DE RÉFÉRENCE — celui
dont on lit le pattern (ADR-005 / CLAUDE §7) : la valeur est orientée pour que
« positif = favorable au joueur de référence ».

Deux niveaux de valeur, réutilisant l'existant (PAS de nouvel estimateur) :
- Δv télescopique par coup (`RallyValueModel` + Markov, J4) : pour un point,
  Σ_coups Δv = issue(0/1) − base. Orienté ensuite vers le joueur de référence.
- Décomposition Shot_IQ / VACC par coup (V(a|s), J9/J10) : coût de décision vs
  résidu d'exécution, conservée À CHAQUE NIVEAU (par coup) et agrégée sur la paire.

Jalon : J20 — Séquences tactiques (extraction + valeur + Shot_IQ/VACC).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import player_policy as pp
from src.models import shot_quality

# Contexte enrichi porté par chaque coup d'une séquence (J17/J18/J19).
SHOT_CONTEXT = ["skill_type", "game_phase", "off_def_band", "direction"]


def shot_value_table(
    points: pd.DataFrame,
    p1_serve: float | None = None,
    p1_return: float | None = None,
    model: shot_quality.RallyValueModel | None = None,
    best_of: int = 3,
) -> pd.DataFrame:
    """Trajectoire de valeur par coup (Δv télescopique), alignée sur la table de coups.

    Enveloppe `shot_quality.compute_match_sq` (J4) et ajoute l'identité du serveur
    et un index de coup 0-based (`shot_index0`) pour la jointure avec
    `build_shot_table`. `dv` (= Δv perspective serveur) télescope par point.

    Args:
        points: DataFrame point-par-point.
        p1_serve, p1_return: taux de Player1 (estimés si None).
        model: `RallyValueModel` (ajusté sur `points` si None).
        best_of: nombre de sets.

    Returns:
        DataFrame : match_id, Pt, shot_index (1-based), shot_index0 (0-based),
        striker (1/2), server (1/2), shot_type, ending, v_before, v_after, dv,
        importance, sq_match.
    """
    sqm = shot_quality.compute_match_sq(points, p1_serve, p1_return, model, best_of)
    if len(sqm) == 0:
        return sqm.assign(
            server=pd.Series(dtype=int), shot_index0=pd.Series(dtype=int),
            dv=pd.Series(dtype=float),
        )
    out = sqm.copy()
    # Le coup d'index 1-based impair est frappé par le serveur ; sinon par l'autre.
    odd = (out["shot_index"] % 2 == 1)
    out["server"] = np.where(odd, out["striker"], 3 - out["striker"]).astype(int)
    out["shot_index0"] = out["shot_index"].astype(int) - 1
    out = out.rename(columns={"sq_point": "dv"})
    return out


def attach_context(
    values: pd.DataFrame, shots: pd.DataFrame, points: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Joint le contexte enrichi (palette, off/déf, noms, importance) aux Δv par coup.

    Args:
        values: sortie de `shot_value_table` (clé `shot_index0`).
        shots: table de coups (`build_shot_table`) du même ensemble de points.
        points: points (pour l'importance binaire) ; si None, importance="low".

    Returns:
        Copie de `values` enrichie de hitter, server_name, returner_name,
        skill_type, game_phase, off_def_band, direction, importance.
    """
    pal = pp.add_palette(shots)
    keep = [
        "match_id", "Pt", "shot_index", "hitter", "server_name", "returner_name",
        "skill_type", "game_phase", "off_def_band", "direction",
    ]
    pal = pal[keep].rename(columns={"shot_index": "shot_index0"})
    out = values.merge(pal, on=["match_id", "Pt", "shot_index0"], how="left")

    if points is not None:
        pr = shot_quality.point_pressure(points)
        pr = pr.assign(match_id=points["match_id"].to_numpy(), Pt=points["Pt"].to_numpy())
        out = out.merge(pr[["match_id", "Pt", "high_pressure"]], on=["match_id", "Pt"], how="left")
        out["importance"] = np.where(out["high_pressure"].fillna(False), "high", "low")
        out = out.drop(columns="high_pressure")
    else:
        out["importance"] = "low"
    return out


# Colonnes d'une paire de séquence extraite.
PAIR_COLS = [
    "match_id", "Pt", "reference", "shot_index0", "importance",
    "skill_1", "phase_1", "band_1", "dir_1",      # coup du joueur de référence
    "skill_2", "dir_2",                            # réponse adverse
    "dv_1", "dv_2", "seq_value",                   # Δv orientés référence + agrégat
]


def extract_pairs(valued: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Extrait les paires (coup de référence -> réponse) orientées vers `reference`.

    On ne garde que les paires dont le PREMIER coup est frappé par le joueur de
    référence : c'est SON pattern qu'on lit. La valeur de chaque coup est orientée
    vers la référence (positif = favorable). `seq_value` = somme des deux Δv.

    Args:
        valued: coups valorisés et contextualisés (`attach_context`), avec
            `hitter`, `server_name`, `dv`.
        reference: joueur de référence (nom canonique).

    Returns:
        DataFrame des paires (`PAIR_COLS`), une ligne par paire consécutive du
        joueur de référence.
    """
    if len(valued) == 0:
        return pd.DataFrame(columns=PAIR_COLS)
    df = valued.sort_values(["match_id", "Pt", "shot_index0"]).copy()
    # Orientation vers la référence : +1 si elle servait ce point, sinon -1.
    sign = np.where(df["server_name"].to_numpy() == reference, 1.0, -1.0)
    df["dv_ref"] = df["dv"].to_numpy() * sign

    rows = []
    for (mid, pt), g in df.groupby(["match_id", "Pt"], sort=False):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            if a["hitter"] != reference:
                continue
            rows.append(
                {
                    "match_id": mid, "Pt": pt, "reference": reference,
                    "shot_index0": int(a["shot_index0"]), "importance": a.get("importance"),
                    "skill_1": a.get("skill_type"), "phase_1": a.get("game_phase"),
                    "band_1": a.get("off_def_band"), "dir_1": a.get("direction"),
                    "skill_2": b.get("skill_type"), "dir_2": b.get("direction"),
                    "dv_1": float(a["dv_ref"]), "dv_2": float(b["dv_ref"]),
                    "seq_value": float(a["dv_ref"] + b["dv_ref"]),
                }
            )
    return pd.DataFrame(rows, columns=PAIR_COLS)


def attach_pair_decomposition(pairs: pd.DataFrame, decomp: pd.DataFrame) -> pd.DataFrame:
    """Attache la décomposition Shot_IQ/VACC du COUP DE RÉFÉRENCE à chaque paire.

    `decomp` est une table par coup (sortie de `shot_quality.compute_shot_iq` +
    `add_decomposition`) indexée par (match_id, Pt, shot_index0) avec `shot_iq`,
    `vacc`, `sq`. La décomposition du premier coup (celui de la référence) est
    portée au niveau de la paire — décision vs exécution du pattern lu.

    Args:
        pairs: sortie d'`extract_pairs`.
        decomp: décomposition par coup (`shot_iq`, `vacc`, `sq`, `shot_index0`).

    Returns:
        Copie de `pairs` avec `shot_iq_1`, `vacc_1`, `sq_1` (NaN si non disponible).
    """
    if len(pairs) == 0:
        return pairs.assign(shot_iq_1=np.nan, vacc_1=np.nan, sq_1=np.nan)
    cols = ["match_id", "Pt", "shot_index0", "shot_iq", "vacc", "sq"]
    d = decomp[cols].rename(columns={"shot_iq": "shot_iq_1", "vacc": "vacc_1", "sq": "sq_1"})
    return pairs.merge(d, on=["match_id", "Pt", "shot_index0"], how="left")


def summarize_pairs(
    pairs: pd.DataFrame, by: list[str], min_count: int = 1
) -> pd.DataFrame:
    """Agrège la valeur de séquence par contexte (compétence, direction, phase...).

    Args:
        pairs: sortie d'`extract_pairs`.
        by: colonnes de regroupement (ex. ["skill_1", "dir_1"]).
        min_count: effectif minimal d'un groupe pour le conserver.

    Returns:
        DataFrame : `by` + n (effectif), mean_value (valeur de séquence moyenne),
        trié par `mean_value` décroissant.
    """
    if len(pairs) == 0:
        return pd.DataFrame(columns=by + ["n", "mean_value"])
    g = pairs.groupby(by, dropna=False)["seq_value"].agg(n="size", mean_value="mean").reset_index()
    g = g[g["n"] >= min_count]
    return g.sort_values("mean_value", ascending=False).reset_index(drop=True)
