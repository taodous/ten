"""Encodage du score en état de chaîne de Markov.

Ce module traduit les colonnes de score brutes du MCP (`Set1`, `Set2`, `Gm1`,
`Gm2`, `Pts`, `Svr`, `TbSet`) en un état structuré exploitable par le modèle de
valeur V(s). Il gère la subtilité Deuce / Ad-In / Ad-Out et la détection des
tie-breaks (la colonne `TB?` est absente du CSV brut et doit être dérivée).

CONVENTION — état RELATIF AU SERVEUR. Le score de point est normalisé du point
de vue du serveur : `AD_IN` = avantage serveur, `AD_OUT` = avantage retourneur,
et un score numérique "40-15" signifie "serveur 40, retourneur 15". Ce choix est
imposé par la sémantique des constantes du projet et par le modèle de Markov
(J3), qui raisonne en P(serveur gagne | p_serve). Les jeux/sets restent exposés
en absolu (set1/set2/gm1/gm2 = Player1/Player2) ET en relatif au serveur.

DÉTECTION TIE-BREAK. Un jeu normal numérote en {0, 15, 30, 40, AD} ; un tie-break
numérote en {0, 1, 2, ...}. Le seul score ambigu est "0-0" : il est résolu via
le contexte des jeux (6-6, 8-8...). Limite connue : le tout premier point ("0-0")
d'un super tie-break décisif joué à 0-0 jeux est classé comme jeu normal ; tous
les points suivants ("1-0"...) sont correctement identifiés.

Voir CLAUDE.md §9 (structure des états) et §10 (gestion du Deuce).

Jalon : J2 — Encoder le score en état de Markov.
"""

from __future__ import annotations

import pandas as pd

# Représentation canonique des points de jeu non numériques (relatifs serveur).
DEUCE = "Deuce"
AD_IN = "Ad-In"    # avantage au serveur
AD_OUT = "Ad-Out"  # avantage au retourneur

# Tokens de score d'un jeu normal et leur valeur entière (nombre de points).
_GAME_TOKENS = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}
# Tokens non-zéro propres au comptage d'un jeu normal (jamais en tie-break).
_NORMAL_ONLY = {"15", "30", "40", "AD"}


def _split_pts(pts: str) -> tuple[str, str]:
    """Sépare un score `Pts` brut en (score Player1, score Player2).

    Args:
        pts: score brut du jeu MCP (ex: "30-15", "AD-40", "6-3").

    Returns:
        Couple (token Player1, token Player2).

    Raises:
        ValueError: si `pts` n'a pas la forme "X-Y".
    """
    pts = (pts or "").strip()
    if "-" not in pts:
        raise ValueError(f"Score Pts invalide : {pts!r}")
    a, b = pts.split("-", 1)
    return a, b


def _at_tiebreak_game(gm1, gm2, tbset) -> bool:
    """Indique si les jeux correspondent au jeu décisif d'un set à tie-break.

    Le tie-break standard se joue à 6-6 (pro-sets : 8-8...) lorsque le set est
    décidé au tie-break (`TbSet == 1`). Un set à avantages (`TbSet == 0`)
    continue en jeux normaux à 6-6 : ce n'est alors PAS un tie-break.
    """
    if tbset is None or pd.isna(tbset) or int(tbset) != 1:
        return False
    if gm1 is None or gm2 is None or pd.isna(gm1) or pd.isna(gm2):
        return False
    return int(gm1) == int(gm2) and int(gm1) >= 6


def is_tiebreak_point(
    pts: str,
    gm1: int | None = None,
    gm2: int | None = None,
    tbset: int | None = None,
) -> bool:
    """Détermine si un point est joué dans un tie-break.

    La détection privilégie le contexte des jeux (jeu décisif d'un set à
    tie-break), ce qui couvre les tie-breaks longs (15-14...) où la numérotation
    seule serait ambiguë avec les points de jeu (token "15"). La numérotation de
    `Pts` sert ensuite à identifier les super tie-breaks décisifs (jeux à 0-0).

    Args:
        pts: score brut du jeu MCP.
        gm1: jeux gagnés par Player1 dans le set.
        gm2: jeux gagnés par Player2 dans le set.
        tbset: `1` si le set est décidé au tie-break, `0` sinon.

    Returns:
        True si le point appartient à un tie-break.
    """
    try:
        a, b = _split_pts(pts)
    except ValueError:
        return False

    # 1) Token 30/40/AD : jamais en tie-break => jeu normal (couvre les sets
    #    décisifs à règle 12-12 jouant des jeux normaux au-delà de 6-6).
    if a in {"30", "40", "AD"} or b in {"30", "40", "AD"}:
        return False

    # 2) Token numérique hors {0, 15} (1..14, 16, ...) : tie-break sans ambiguïté.
    def _is_tb_number(tok: str) -> bool:
        return tok.isdigit() and tok not in {"0", "15"}

    if _is_tb_number(a) or _is_tb_number(b):
        return True

    # 3) Reste {0, 15} : "15-0"/"0-15" sont des scores de tie-break impossibles
    #    => jeu normal. "0-0" et "15-15" sont ambigus => contexte des jeux.
    if {a, b} == {"0", "15"}:
        return False
    return _at_tiebreak_game(gm1, gm2, tbset)


def parse_point_score(
    pts: str, server: int, is_tiebreak: bool | None = None
) -> str:
    """Normalise le score du jeu en cours en étiquette canonique RELATIVE serveur.

    Args:
        pts: score brut du jeu MCP (ex: "30-15", "40-40", "AD-40", "6-3").
        server: `1` si Player1 sert, `2` sinon.
        is_tiebreak: force le mode tie-break ; si None, déduit de `pts` seul
            (le cas ambigu "0-0" est alors traité comme jeu normal).

    Returns:
        Étiquette canonique du point de vue du serveur :
        `DEUCE`, `AD_IN`, `AD_OUT`, ou "S-R" (S = points serveur, R = retourneur).
    """
    a, b = _split_pts(pts)
    # Orientation serveur : (serveur, retourneur).
    srv, ret = (a, b) if server == 1 else (b, a)

    tb = is_tiebreak if is_tiebreak is not None else is_tiebreak_point(pts)
    if tb:
        return f"{srv}-{ret}"

    # Jeu normal : collapse Deuce / Avantage.
    if srv == "AD":
        return AD_IN
    if ret == "AD":
        return AD_OUT
    if srv == "40" and ret == "40":
        return DEUCE
    return f"{srv}-{ret}"


def _point_counts(srv_tok: str, ret_tok: str, is_tiebreak: bool) -> tuple[int, int]:
    """Convertit les tokens de score en nombres de points (serveur, retourneur).

    Args:
        srv_tok: token de score du serveur (orienté serveur).
        ret_tok: token de score du retourneur.
        is_tiebreak: True si tie-break (numérotation entière directe).

    Returns:
        Couple (points serveur, points retourneur) en entiers.
    """
    if is_tiebreak:
        return int(srv_tok), int(ret_tok)
    return _GAME_TOKENS[srv_tok], _GAME_TOKENS[ret_tok]


def encode_state(row: pd.Series) -> dict:
    """Construit l'état de Markov d'un point à partir d'une ligne de points MCP.

    L'état décrit le score AU DÉBUT du point (avant le service). Les champs de
    jeux/sets sont fournis en absolu (Player1/Player2) et en relatif au serveur ;
    le score de point est relatif au serveur (voir module docstring).

    Args:
        row: ligne du DataFrame point-par-point (une observation = un point).

    Returns:
        Dictionnaire d'état (CLAUDE.md §9) : set1, set2, gm1, gm2, pts, server,
        is_tiebreak, rally_index, phase, plus srv_pts/ret_pts, srv_games/
        ret_games, srv_sets/ret_sets (relatifs au serveur).
    """
    server = int(row["Svr"])
    gm1 = int(row["Gm1"]) if pd.notna(row["Gm1"]) else 0
    gm2 = int(row["Gm2"]) if pd.notna(row["Gm2"]) else 0
    set1 = int(row["Set1"]) if pd.notna(row["Set1"]) else 0
    set2 = int(row["Set2"]) if pd.notna(row["Set2"]) else 0
    raw_pts = row["Pts"]
    tbset = row["TbSet"] if "TbSet" in row.index else None

    tb = is_tiebreak_point(raw_pts, gm1, gm2, tbset)
    a, b = _split_pts(raw_pts)
    srv_tok, ret_tok = (a, b) if server == 1 else (b, a)
    srv_pts, ret_pts = _point_counts(srv_tok, ret_tok, tb)

    # Orientation serveur des jeux et sets.
    srv_games, ret_games = (gm1, gm2) if server == 1 else (gm2, gm1)
    srv_sets, ret_sets = (set1, set2) if server == 1 else (set2, set1)

    return {
        "set1": set1,
        "set2": set2,
        "gm1": gm1,
        "gm2": gm2,
        "pts": parse_point_score(raw_pts, server, is_tiebreak=tb),
        "server": server,
        "is_tiebreak": tb,
        "rally_index": 0,
        "phase": "serve",
        "srv_pts": srv_pts,
        "ret_pts": ret_pts,
        "srv_games": srv_games,
        "ret_games": ret_games,
        "srv_sets": srv_sets,
        "ret_sets": ret_sets,
    }


def encode_states(points: pd.DataFrame) -> pd.DataFrame:
    """Encode l'état de Markov pour tous les points d'un DataFrame.

    Args:
        points: DataFrame point-par-point du MCP (issu de `loader.load_points`).

    Returns:
        DataFrame des états encodés, aligné sur l'index de `points`.
    """
    states = [encode_state(row) for _, row in points.iterrows()]
    return pd.DataFrame(states, index=points.index)
