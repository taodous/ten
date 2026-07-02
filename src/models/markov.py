"""Modèle de valeur V(s) et importance I(s) — chaîne de Markov hiérarchique.

Implémente la win probability analytique de Newton & Aslam (2006) sur la
hiérarchie Point → Jeu → Set → Match, ainsi que l'importance d'un point I(s)
au sens de Klaassen & Magnus (2001).

Formules de référence (CLAUDE.md §5) :
    V(s) = P(gagner le MATCH | état de score courant s)
    I(s) = P(gagner le match | gagner le point t) - P(gagner le match | perdre)

Hypothèses du modèle (Phase 0 — POC) :
- Points iid conditionnellement à qui sert : un joueur gagne un point sur son
  service avec prob `p_serve`, sur le service adverse avec `p_return`.
- Set à tie-break à 6-6 (les sets à avantages sont approximés par un tie-break
  au point d'égalité — effet négligeable, formats quasi disparus).
- Sets futurs (non commencés) évalués avec une probabilité de set "neutre"
  (moyenne sur le premier serveur) ; le set EN COURS utilise l'état partiel exact
  (jeux + points + serveur courant).

Jalon : J3 — Implémenter V(s) et I(s).
"""

from __future__ import annotations

from functools import lru_cache

# Valeur entière des points de jeu : 0/15/30/40 -> 0/1/2/3, AD -> 4.
_POINT_VALUE = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}


# --------------------------------------------------------------------------
# Niveau POINT -> JEU
# --------------------------------------------------------------------------

def _game_win_prob(srv_pts: int, ret_pts: int, p: float) -> float:
    """P(le serveur gagne le jeu) depuis un score de points, prob de point `p`.

    Args:
        srv_pts: points du serveur dans le jeu (0,1,2,3 ; zone deuce >=3).
        ret_pts: points du retourneur.
        p: probabilité que le serveur gagne un point.

    Returns:
        Probabilité que le serveur remporte le jeu.
    """
    q = 1.0 - p

    @lru_cache(maxsize=None)
    def rec(s: int, r: int) -> float:
        if s >= 4 and s - r >= 2:
            return 1.0
        if r >= 4 and r - s >= 2:
            return 0.0
        # Deuce (égalité à >=3) : formule fermée p²/(p²+q²).
        if s >= 3 and r >= 3 and s == r:
            denom = p * p + q * q
            return p * p / denom if denom > 0 else 0.0
        return p * rec(s + 1, r) + q * rec(s, r + 1)

    return rec(srv_pts, ret_pts)


def prob_win_game(p: float) -> float:
    """Probabilité de gagner un jeu sur service depuis 0-0.

    Args:
        p: probabilité de gagner un point sur service.

    Returns:
        Probabilité analytique de remporter le jeu.
    """
    return _game_win_prob(0, 0, p)


# --------------------------------------------------------------------------
# Niveau TIE-BREAK
# --------------------------------------------------------------------------

def _tb_server_is_a(point_index: int, first_server_is_a: bool) -> bool:
    """Indique si A sert le `point_index`-ième point d'un tie-break (1-based).

    Schéma de service : A sert le point 1, puis alternance par paires
    (B sert 2-3, A sert 4-5, ...).
    """
    if point_index == 1:
        return first_server_is_a
    block = (point_index - 2) // 2
    return first_server_is_a if block % 2 == 1 else not first_server_is_a


def _tiebreak_win_prob(
    i: int, j: int, first_server_is_a: bool, p_serve: float, p_return: float
) -> float:
    """P(A gagne le tie-break) depuis le score (i points A, j points B).

    Args:
        i: points de A dans le tie-break.
        j: points de B.
        first_server_is_a: True si A a servi le 1er point du tie-break.
        p_serve: P(A gagne un point sur son service).
        p_return: P(A gagne un point sur le service de B).

    Returns:
        Probabilité que A remporte le tie-break.
    """
    # Au point d'égalité >=6-6, formule fermée (une paire = un service chacun).
    tie_num = p_serve * p_return
    tie_den = p_serve * p_return + (1.0 - p_serve) * (1.0 - p_return)
    tie_val = tie_num / tie_den if tie_den > 0 else 0.0

    @lru_cache(maxsize=None)
    def rec(a: int, b: int) -> float:
        if a >= 7 and a - b >= 2:
            return 1.0
        if b >= 7 and b - a >= 2:
            return 0.0
        if a >= 6 and b >= 6 and a == b:
            return tie_val
        a_serves = _tb_server_is_a(a + b + 1, first_server_is_a)
        p = p_serve if a_serves else p_return
        return p * rec(a + 1, b) + (1.0 - p) * rec(a, b + 1)

    return rec(i, j)


# --------------------------------------------------------------------------
# Niveau SET
# --------------------------------------------------------------------------

def _set_win_prob(
    a_games: int,
    b_games: int,
    a_serves_next: bool,
    p_serve: float,
    p_return: float,
) -> float:
    """P(A gagne le set) depuis un score de jeux, jeux à venir FRAIS (0-0 points).

    Args:
        a_games: jeux gagnés par A dans le set.
        b_games: jeux gagnés par B.
        a_serves_next: True si A sert le prochain jeu.
        p_serve: P(A gagne un point sur son service).
        p_return: P(A gagne un point sur le service de B).

    Returns:
        Probabilité que A remporte le set.
    """
    hold = _game_win_prob(0, 0, p_serve)               # A tient son service
    brk = 1.0 - _game_win_prob(0, 0, 1.0 - p_return)   # A breake B

    @lru_cache(maxsize=None)
    def rec(a: int, b: int, a_serves: bool) -> float:
        # Tie-break au point d'égalité >=6-6 (premier serveur = serveur du jeu 13).
        if a >= 6 and b >= 6 and a == b:
            return _tiebreak_win_prob(0, 0, a_serves, p_serve, p_return)
        if a >= 6 and a - b >= 2:
            return 1.0
        if b >= 6 and b - a >= 2:
            return 0.0
        p_game = hold if a_serves else brk
        return p_game * rec(a + 1, b, not a_serves) + (1.0 - p_game) * rec(a, b + 1, not a_serves)

    return rec(a_games, b_games, a_serves_next)


def prob_win_set(p_serve: float, p_return: float) -> float:
    """Probabilité de gagner un set depuis 0-0 (A sert le 1er jeu).

    Args:
        p_serve: probabilité de gagner un point sur son service.
        p_return: probabilité de gagner un point sur le service adverse.

    Returns:
        Probabilité analytique de remporter le set.
    """
    return _set_win_prob(0, 0, True, p_serve, p_return)


def _neutral_set_prob(p_serve: float, p_return: float) -> float:
    """Probabilité de gagner un set FRAIS, moyennée sur le premier serveur.

    Sert à évaluer les sets futurs sans suivre l'alternance exacte du serveur
    (effet de second ordre ; préserve la symétrie pour joueurs identiques).
    """
    return 0.5 * (
        _set_win_prob(0, 0, True, p_serve, p_return)
        + _set_win_prob(0, 0, False, p_serve, p_return)
    )


# --------------------------------------------------------------------------
# Niveau MATCH
# --------------------------------------------------------------------------

def _match_race(a_sets: int, b_sets: int, sets_to_win: int, p_set: float) -> float:
    """P(A atteint `sets_to_win` avant B), chaque set gagné par A avec prob `p_set`.

    Args:
        a_sets: sets déjà gagnés par A.
        b_sets: sets déjà gagnés par B.
        sets_to_win: sets nécessaires pour gagner le match (2 en BO3, 3 en BO5).
        p_set: probabilité que A gagne un set (neutre).

    Returns:
        Probabilité que A remporte le match.
    """
    @lru_cache(maxsize=None)
    def rec(a: int, b: int) -> float:
        if a >= sets_to_win:
            return 1.0
        if b >= sets_to_win:
            return 0.0
        return p_set * rec(a + 1, b) + (1.0 - p_set) * rec(a, b + 1)

    return rec(a_sets, b_sets)


def prob_win_match(p_serve: float, p_return: float, best_of: int = 3) -> float:
    """Probabilité de gagner le match depuis 0-0.

    Args:
        p_serve: probabilité de gagner un point sur son service.
        p_return: probabilité de gagner un point sur le service adverse.
        best_of: nombre total de sets (3 ou 5).

    Returns:
        Probabilité analytique de remporter le match.
    """
    sets_to_win = best_of // 2 + 1
    p_set = _neutral_set_prob(p_serve, p_return)
    return _match_race(0, 0, sets_to_win, p_set)


# --------------------------------------------------------------------------
# Évaluation depuis un état courant : V(s) et I(s)
# --------------------------------------------------------------------------

def _to_internal(state: dict, perspective: int) -> dict:
    """Projette un état (CLAUDE.md §9) en représentation absolue orientée perspective.

    Args:
        state: état issu de `score_parser.encode_state`.
        perspective: joueur de référence (1 ou 2) dont on calcule la win prob.

    Returns:
        Dict {a_sets, b_sets, a_games, b_games, a_pts, b_pts, a_serves,
        is_tiebreak} du point de vue du joueur `perspective` (A).
    """
    server = int(state["server"])
    srv_pts = int(state["srv_pts"])
    ret_pts = int(state["ret_pts"])
    # Points absolus Player1/Player2 puis orientation perspective.
    p1_pts, p2_pts = (srv_pts, ret_pts) if server == 1 else (ret_pts, srv_pts)
    p1_games, p2_games = int(state["gm1"]), int(state["gm2"])
    p1_sets, p2_sets = int(state["set1"]), int(state["set2"])

    if perspective == 1:
        a_sets, b_sets = p1_sets, p2_sets
        a_games, b_games = p1_games, p2_games
        a_pts, b_pts = p1_pts, p2_pts
    else:
        a_sets, b_sets = p2_sets, p1_sets
        a_games, b_games = p2_games, p1_games
        a_pts, b_pts = p2_pts, p1_pts

    return {
        "a_sets": a_sets,
        "b_sets": b_sets,
        "a_games": a_games,
        "b_games": b_games,
        "a_pts": a_pts,
        "b_pts": b_pts,
        "a_serves": server == perspective,
        "is_tiebreak": bool(state["is_tiebreak"]),
    }


def _current_set_prob(internal: dict, p_serve: float, p_return: float) -> float:
    """P(A gagne le set EN COURS) depuis l'état partiel (jeux + points + serveur)."""
    a_games, b_games = internal["a_games"], internal["b_games"]
    a_pts, b_pts = internal["a_pts"], internal["b_pts"]
    a_serves = internal["a_serves"]

    if internal["is_tiebreak"]:
        # Premier serveur du tie-break déduit du serveur courant et des points joués.
        played = a_pts + b_pts
        first_a = _tb_server_is_a(played + 1, True) == a_serves
        return _tiebreak_win_prob(a_pts, b_pts, first_a, p_serve, p_return)

    # Probabilité de gagner le jeu en cours depuis son score de points.
    if a_serves:
        p_cur_game = _game_win_prob(a_pts, b_pts, p_serve)
    else:
        # B sert : B gagne un point sur son service avec prob (1 - p_return).
        p_cur_game = 1.0 - _game_win_prob(b_pts, a_pts, 1.0 - p_return)

    # Le set continue avec des jeux frais ; le serveur alterne après ce jeu.
    nxt = not a_serves
    return (
        p_cur_game * _set_win_prob(a_games + 1, b_games, nxt, p_serve, p_return)
        + (1.0 - p_cur_game) * _set_win_prob(a_games, b_games + 1, nxt, p_serve, p_return)
    )


def _value_internal(
    internal: dict, p_serve: float, p_return: float, best_of: int
) -> float:
    """Calcule P(A gagne le match) depuis une représentation interne."""
    sets_to_win = best_of // 2 + 1
    a_sets, b_sets = internal["a_sets"], internal["b_sets"]

    # Match déjà décidé (sécurité).
    if a_sets >= sets_to_win:
        return 1.0
    if b_sets >= sets_to_win:
        return 0.0

    p_cur_set = _current_set_prob(internal, p_serve, p_return)
    p_set = _neutral_set_prob(p_serve, p_return)
    return (
        p_cur_set * _match_race(a_sets + 1, b_sets, sets_to_win, p_set)
        + (1.0 - p_cur_set) * _match_race(a_sets, b_sets + 1, sets_to_win, p_set)
    )


def compute_V(
    state: dict,
    p_serve: float,
    p_return: float,
    best_of: int = 3,
    perspective: int = 1,
) -> float:
    """Calcule V(s) : probabilité que `perspective` gagne le match depuis l'état.

    Args:
        state: état de Markov (CLAUDE.md §9, issu de `encode_state`).
        p_serve: P(perspective gagne un point sur son service).
        p_return: P(perspective gagne un point sur le service adverse).
        best_of: nombre total de sets (3 ou 5).
        perspective: joueur de référence (1 ou 2).

    Returns:
        Win probability du joueur `perspective` dans l'état `state`.
    """
    internal = _to_internal(state, perspective)
    return _value_internal(internal, p_serve, p_return, best_of)


def _advance(internal: dict, a_wins_point: bool) -> dict:
    """Fait avancer l'état d'un point, gagné par A (`a_wins_point`) ou B.

    Gère la cascade du score : point -> jeu -> set, deuce/avantage, tie-break,
    bascule du serveur au changement de jeu.

    Args:
        internal: représentation interne (orientée A).
        a_wins_point: True si A gagne le point, False si B le gagne.

    Returns:
        Nouvelle représentation interne après le point.
    """
    s = dict(internal)
    a_serves = s["a_serves"]

    def new_game(winner_is_a: bool) -> None:
        """Applique la victoire d'un jeu et la cascade set/tie-break."""
        if winner_is_a:
            s["a_games"] += 1
        else:
            s["b_games"] += 1
        s["a_pts"] = s["b_pts"] = 0
        s["a_serves"] = not s["a_serves"]  # le service change de joueur
        ag, bg = s["a_games"], s["b_games"]
        if ag >= 6 and ag - bg >= 2:
            _new_set(True)
        elif bg >= 6 and bg - ag >= 2:
            _new_set(False)
        elif ag == 6 and bg == 6:
            s["is_tiebreak"] = True  # le serveur courant sert le 1er point du TB

    def _new_set(winner_is_a: bool) -> None:
        if winner_is_a:
            s["a_sets"] += 1
        else:
            s["b_sets"] += 1
        s["a_games"] = s["b_games"] = 0
        s["a_pts"] = s["b_pts"] = 0
        s["is_tiebreak"] = False

    if s["is_tiebreak"]:
        if a_wins_point:
            s["a_pts"] += 1
        else:
            s["b_pts"] += 1
        ap, bp = s["a_pts"], s["b_pts"]
        if ap >= 7 and ap - bp >= 2:
            _new_set(True)
        elif bp >= 7 and bp - ap >= 2:
            _new_set(False)
        else:
            # Serveur du prochain point : schéma 1-2-2 ancré sur le 1er serveur
            # du tie-break (déduit de l'état AVANT ce point).
            first_a = _tb_first_server(internal)
            s["a_serves"] = _tb_server_is_a(ap + bp + 1, first_a)
        return s

    # Jeu normal : incrément du point gagnant avec gestion deuce/avantage.
    if a_wins_point:
        s["a_pts"] += 1
    else:
        s["b_pts"] += 1
    ap, bp = s["a_pts"], s["b_pts"]
    if ap >= 4 and ap - bp >= 2:
        new_game(True)
    elif bp >= 4 and bp - ap >= 2:
        new_game(False)
    elif ap >= 4 and bp >= 4:
        # Retour à deuce (40-40) après un avantage non concrétisé.
        s["a_pts"] = s["b_pts"] = 3
    return s


def _tb_first_server(internal: dict) -> bool:
    """Déduit qui (A ?) a servi le 1er point du tie-break en cours."""
    played = internal["a_pts"] + internal["b_pts"]
    return _tb_server_is_a(played + 1, True) == internal["a_serves"]


def compute_I(
    state: dict,
    p_serve: float,
    p_return: float,
    best_of: int = 3,
    perspective: int = 1,
) -> float:
    """Calcule l'importance I(s) du point : sensibilité de V au résultat du point.

    I(s) = V(s | `perspective` gagne le point) - V(s | `perspective` perd le point).

    Args:
        state: état de Markov (CLAUDE.md §9).
        p_serve: P(perspective gagne un point sur son service).
        p_return: P(perspective gagne un point sur le service adverse).
        best_of: nombre total de sets (3 ou 5).
        perspective: joueur de référence (1 ou 2).

    Returns:
        Importance du point (>= 0), différence de win probability selon l'issue.
    """
    internal = _to_internal(state, perspective)
    v_win = _value_internal(_advance(internal, True), p_serve, p_return, best_of)
    v_lose = _value_internal(_advance(internal, False), p_serve, p_return, best_of)
    return v_win - v_lose


# --------------------------------------------------------------------------
# Importance situationnelle I(s) (Klaassen & Magnus) — usage pipeline (J32)
# --------------------------------------------------------------------------
#
# I(s) est une propriété du SCORE (pas du joueur) : combien le résultat du point
# pèse sur l'issue du match. On l'évalue dans un match NEUTRE où chaque joueur
# tient son service avec `p_server` (donc gagne sur retour avec 1 - p_server).
# Étant une DIFFÉRENCE de win probabilities, I(s) est symétrique (même valeur du
# point de vue serveur ou retourneur). Mémoïsé par état pour rester rapide à
# l'échelle du million de points.

# Taux de gain sur service moyen ATP (référence neutre pour I(s) situationnel).
DEFAULT_P_SERVER = 0.64

# Champs de l'état qui déterminent I(s) (clé de mémoïsation).
IMPORTANCE_KEYS = ("set1", "set2", "gm1", "gm2", "srv_pts", "ret_pts", "is_tiebreak", "server")


@lru_cache(maxsize=None)
def _point_importance_cached(key: tuple, p_server: float, best_of: int) -> float:
    """I(s) mémoïsé pour une clé d'état (voir `IMPORTANCE_KEYS`)."""
    set1, set2, gm1, gm2, srv_pts, ret_pts, is_tb, server = key
    state = {
        "set1": set1, "set2": set2, "gm1": gm1, "gm2": gm2,
        "srv_pts": srv_pts, "ret_pts": ret_pts, "is_tiebreak": is_tb, "server": server,
    }
    # Perspective = serveur ; modèle neutre (les deux tiennent avec p_server).
    return compute_I(
        state, p_serve=p_server, p_return=1.0 - p_server,
        best_of=best_of, perspective=server,
    )


def point_importance(state: dict, p_server: float = DEFAULT_P_SERVER, best_of: int = 3) -> float:
    """Importance I(s) d'un point, situationnelle et symétrique (J32).

    I(s) = V(s | le serveur gagne le point) − V(s | le serveur perd le point),
    évaluée dans un match neutre (chaque joueur tient son service avec `p_server`).
    Réutilise `compute_I` / V(s) validés (Phase 0), sans dupliquer le solveur.

    Args:
        state: état de Markov (issu de `encode_state`) ; doit contenir les champs
            de `IMPORTANCE_KEYS`.
        p_server: probabilité qu'un joueur gagne un point sur son service (neutre).
        best_of: nombre total de sets (3 ou 5).

    Returns:
        Importance du point (>= 0). Symétrique serveur/retourneur.
    """
    key = (
        int(state["set1"]), int(state["set2"]), int(state["gm1"]), int(state["gm2"]),
        int(state["srv_pts"]), int(state["ret_pts"]),
        bool(state["is_tiebreak"]), int(state["server"]),
    )
    return _point_importance_cached(key, float(p_server), int(best_of))
