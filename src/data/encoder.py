"""Décodage des séquences de coups MCP (colonnes `1st` / `2nd`).

Ce module traduit les séquences brutes de codes du MCP en événements de coups
structurés (type, direction, profondeur, position, issue) et en dérive les
champs de point absents du CSV brut (isAce, rallyCount, isUnforced...).

NOTATION RÉELLE MCP (source : Quick Start Guide de Tennis Abstract — diffère de
la table simplifiée de CLAUDE.md §4) :

- Service (1er code) : direction `4` large / `5` corps / `6` au T / `0` inconnu.
- Coups : lettre de type + direction (1/2/3) + profondeur (7/8/9) + position.
    Types : f coup droit, b revers, r slice CD, s slice revers, v volée,
            l lob, o smash (+ extensions m/u/y/z/h/i/j/k/p/t/q tolérées).
    Direction : 1 côté CD droitier, 2 centre, 3 côté revers droitier.
    Profondeur (retours surtout) : 7 court, 8 moyen, 9 profond.
    Position : `+` approche, `-` à la volée/au filet, `=` au fond.
- Fin de point : `*` winner, `@` faute non-forcée, `#` faute forcée.
    Placement de la faute : `n` filet, `w` large, `d` long, `x` large+long.

Convention de comptage : un coup qui termine sur une faute (`@`/`#`) n'est pas
compté dans `rally_count` ("including the serve, excluding errors").

Jalon : J1 — Parser les données brutes MCP (codes de séquence).
"""

from __future__ import annotations

import pandas as pd

# --- Tables de codes (notation réelle MCP) ---------------------------------

# Directions de service (1er token de la séquence).
SERVE_DIRECTIONS = {"4": "wide", "5": "body", "6": "t", "0": "unknown"}

# Lettres de type de coup. Le guide officiel n'en définit que 7 ; les autres
# (extensions connues du MCP) sont tolérées pour ne pas perdre de coups.
SHOT_TYPES = {
    "f": "forehand",
    "b": "backhand",
    "r": "forehand_slice",
    "s": "backhand_slice",
    "v": "volley",
    "l": "lob",
    "o": "overhead",
    # Extensions MCP (rares) — décodées mais regroupées par familles proches.
    "z": "backhand_volley",
    "p": "backhand_overhead",
    "u": "forehand_dropshot",
    "y": "backhand_dropshot",
    "m": "backhand_lob",
    "h": "forehand_halfvolley",
    "i": "backhand_halfvolley",
    "j": "forehand_swinging_volley",
    "k": "backhand_swinging_volley",
    "t": "trick",
    "q": "unknown_shot",
}

# Directions de coup en échange.
SHOT_DIRECTIONS = {"1": "fh_side", "2": "middle", "3": "bh_side"}

# Profondeur du coup.
DEPTHS = {"7": "shallow", "8": "medium", "9": "deep"}

# Position du frappeur sur le court.
POSITIONS = {"+": "approach", "-": "net", "=": "baseline"}

# Placement d'une faute (où la balle a fini hors-jeu / dans le filet).
ERROR_PLACEMENTS = {"n": "net", "w": "wide", "d": "deep", "x": "wide_deep"}

# Codes terminaux de point.
WINNER = "*"
UNFORCED = "@"
FORCED = "#"
ENDINGS = {WINNER, UNFORCED, FORCED}

# --- Axe offensif/défensif (J17, ADR-004 §1) -------------------------------
# Bande ORDINALE de position de contact, du plus défensif au plus offensif.
# Proxy MCP (pas de tracking) : marqueurs de position (`+`/`-`/`=`), familles de
# coups de filet, type de coup défensif (lob) et profondeur du coup PRÉCÉDENT
# (un coup reçu profond repousse le frappeur ; un coup court le fait avancer).
OFF_DEF_BANDS = ("repousse", "neutre", "dans_le_court", "filet")
OFF_DEF_RANK = {b: i for i, b in enumerate(OFF_DEF_BANDS)}

# Familles de coups joués au filet (position offensive avancée).
NET_SHOT_TYPES = {
    "volley", "overhead", "backhand_volley", "backhand_overhead",
    "forehand_halfvolley", "backhand_halfvolley",
    "forehand_swinging_volley", "backhand_swinging_volley",
}
# Coups typiquement défensifs (joué en étant repoussé).
DEFENSIVE_SHOT_TYPES = {"lob", "backhand_lob"}


def classify_off_def_band(event: dict, prev_event: dict | None = None) -> str:
    """Bande ordinale offensive/défensive d'un coup (J17).

    Priorité : marqueur de position explicite > famille du coup (filet, lob) >
    profondeur du coup PRÉCÉDENT (reçu). Le service est neutre par convention.

    Args:
        event: coup décodé (`parse_sequence`), clés `shot_type`, `position`...
        prev_event: coup précédent du point (None pour le service), pour lire la
            profondeur du coup reçu.

    Returns:
        Une des bandes de `OFF_DEF_BANDS` (du plus défensif au plus offensif).
    """
    st = event.get("shot_type")
    pos = event.get("position")
    if st == "serve":
        return "neutre"
    # 1) Position de contact explicitement annotée.
    if st in NET_SHOT_TYPES or pos == "net":
        return "filet"
    if pos == "approach":
        return "dans_le_court"
    if pos == "baseline":
        return "neutre"
    # 2) Coup défensif typé.
    if st in DEFENSIVE_SHOT_TYPES:
        return "repousse"
    # 3) Proxy par la profondeur du coup reçu (précédent).
    prev_depth = prev_event.get("depth") if prev_event else None
    if prev_depth == "deep":
        return "repousse"
    if prev_depth == "shallow":
        return "dans_le_court"
    return "neutre"

_SERVE_DIR_CHARS = set(SERVE_DIRECTIONS)
_SHOT_TYPE_CHARS = set(SHOT_TYPES)
_DIRECTION_CHARS = set(SHOT_DIRECTIONS)
_DEPTH_CHARS = set(DEPTHS)
_POSITION_CHARS = set(POSITIONS)
_PLACEMENT_CHARS = set(ERROR_PLACEMENTS)


def parse_sequence(sequence: str) -> list[dict]:
    """Décode une séquence de codes (`1st`/`2nd`) en liste d'événements de coups.

    Le premier événement décrit toujours le service (`shot_type == "serve"`).
    L'issue terminale du point (winner / faute) et son placement éventuel sont
    attachés au DERNIER événement via les clés `ending` et `error_placement`.

    Args:
        sequence: chaîne brute de codes MCP (ex: "4f29b2b2s1f1f2b2@").

    Returns:
        Liste ordonnée d'événements. Chaque événement est un dict :
        {shot_type, direction, depth, position, ending, error_placement, raw}.
        Liste vide si `sequence` est vide.
    """
    seq = (sequence or "").strip()
    if not seq:
        return []

    events: list[dict] = []
    i = 0
    n = len(seq)

    # --- Service (premier token) ---
    serve = {
        "shot_type": "serve",
        "direction": None,
        "depth": None,
        "position": None,
        "ending": None,
        "error_placement": None,
        "raw": "",
    }
    if seq[0] in _SERVE_DIR_CHARS:
        serve["direction"] = SERVE_DIRECTIONS[seq[0]]
        serve["raw"] = seq[0]
        i = 1
    events.append(serve)

    # --- Coups suivants + codes terminaux ---
    while i < n:
        c = seq[i]

        if c in _SHOT_TYPE_CHARS:
            shot = {
                "shot_type": SHOT_TYPES[c],
                "direction": None,
                "depth": None,
                "position": None,
                "ending": None,
                "error_placement": None,
                "raw": c,
            }
            i += 1
            if i < n and seq[i] in _DIRECTION_CHARS:
                shot["direction"] = SHOT_DIRECTIONS[seq[i]]
                shot["raw"] += seq[i]
                i += 1
            if i < n and seq[i] in _DEPTH_CHARS:
                shot["depth"] = DEPTHS[seq[i]]
                shot["raw"] += seq[i]
                i += 1
            while i < n and seq[i] in _POSITION_CHARS:
                shot["position"] = POSITIONS[seq[i]]
                shot["raw"] += seq[i]
                i += 1
            events.append(shot)

        elif c in _PLACEMENT_CHARS:
            # Placement de faute : se rattache au dernier coup (ou au service).
            events[-1]["error_placement"] = ERROR_PLACEMENTS[c]
            i += 1

        elif c in ENDINGS:
            events[-1]["ending"] = (
                "winner" if c == WINNER else "unforced" if c == UNFORCED else "forced"
            )
            i += 1

        elif c in _POSITION_CHARS:
            events[-1]["position"] = POSITIONS[c]
            i += 1

        else:
            # Code rare / annotation de charting (c, ;, ^, !, S, ...) : ignoré.
            i += 1

    return events


def classify_point(first: str, second: str) -> dict:
    """Dérive l'issue d'un point à partir de ses séquences `1st` et `2nd`.

    Détermine quelle séquence a décidé le point (1er service ou 2nd), le nombre
    de coups, et les indicateurs booléens dérivés du MCP.

    Args:
        first: contenu brut de la colonne `1st`.
        second: contenu brut de la colonne `2nd` (chaîne vide si absente).

    Returns:
        Dictionnaire des champs dérivés : first_in, is_double, is_ace,
        is_unret, is_rally_winner, is_forced, is_unforced, rally_count,
        n_shots, deciding_serve ("1st"/"2nd"), last_hitter ("server"/"returner").
    """
    first = (first or "").strip()
    second = (second or "").strip()

    # Le 1er service est bon si aucun 2nd service n'a été nécessaire.
    first_in = second == ""
    deciding = first if first_in else second
    events = parse_sequence(deciding)

    n_shots = len(events)
    last = events[-1] if events else None
    ending = last["ending"] if last else None
    # Faute "nue" (placement sans symbole terminal) sur le seul service = faute de service.
    is_serve_fault = (
        n_shots <= 1
        and ending is None
        and (last is None or last["error_placement"] is not None)
    )

    # Double faute : un 2nd service a été joué et il s'est soldé par une faute.
    is_double = (not first_in) and is_serve_fault

    # Ace : le service décisif est un winner direct, sans aucun coup en échange.
    is_ace = n_shots == 1 and ending == "winner"

    # Service non retourné en jeu : ace, ou retour (coup n°2) qui part en faute.
    is_unret = (n_shots == 1 and not is_serve_fault) or (
        n_shots == 2 and ending in ("unforced", "forced")
    )

    is_forced = ending == "forced"
    is_unforced = ending == "unforced"
    # Winner en échange : winner frappé après le service (exclut l'ace).
    is_rally_winner = ending == "winner" and n_shots >= 2

    # rally_count : coups réussis, service inclus, coup fautif exclu.
    ended_in_error = is_forced or is_unforced or is_serve_fault
    rally_count = max(n_shots - (1 if ended_in_error else 0), 0)

    # Frappeur du dernier coup codé : service = coup 1 (serveur), alternance ensuite.
    last_hitter = "server" if n_shots % 2 == 1 else "returner"
    other = "returner" if last_hitter == "server" else "server"

    # Vainqueur du point (rôle serveur/retourneur). Subtilité MCP : un `@`/`#`
    # collé AU SERVICE (n_shots == 1) n'est pas une faute du serveur mais un
    # retour adverse (non codé) forcé/manqué -> le serveur gagne. Sur un coup
    # d'échange codé, la faute est celle de son frappeur, qui perd.
    if n_shots == 0 or (ending is None and not is_serve_fault):
        winner_role = None  # séquence vide ou artefact de charting non décodable
    elif is_serve_fault:
        winner_role = "returner"  # faute de service (dont double faute)
    elif ending == "winner":
        winner_role = last_hitter
    elif n_shots == 1:
        winner_role = "server"  # service gagnant (retour forcé/manqué)
    else:
        winner_role = other  # faute (forcée/non-forcée) du dernier frappeur

    return {
        "first_in": first_in,
        "is_double": is_double,
        "is_ace": is_ace,
        "is_unret": is_unret,
        "is_rally_winner": is_rally_winner,
        "is_forced": is_forced,
        "is_unforced": is_unforced,
        "rally_count": rally_count,
        "n_shots": n_shots,
        "deciding_serve": "1st" if first_in else "2nd",
        "last_hitter": last_hitter,
        "winner_role": winner_role,
        "ending": ending,
    }


def derive_point_features(points: pd.DataFrame) -> pd.DataFrame:
    """Calcule les colonnes dérivées du MCP absentes du CSV brut.

    Reproduit les champs documentés en CLAUDE.md §4 ("colonnes dérivées") à
    partir des codes `1st`/`2nd` et du score : Ret, isAce, isDouble, isUnret,
    isRallyWinner, isForced, isUnforced, isSvrWinner, rallyCount, first_in.

    Args:
        points: DataFrame point-par-point du MCP (issu de `loader.load_points`).

    Returns:
        Copie de `points` enrichie des colonnes dérivées (préfixées ou nommées
        selon la convention du projet).
    """
    df = points.copy()

    derived = [
        classify_point(f, s)
        for f, s in zip(df.get("1st", ""), df.get("2nd", ""))
    ]
    feats = pd.DataFrame(derived, index=df.index)

    df["first_in"] = feats["first_in"]
    df["is_ace"] = feats["is_ace"]
    df["is_double"] = feats["is_double"]
    df["is_unret"] = feats["is_unret"]
    df["is_rally_winner"] = feats["is_rally_winner"]
    df["is_forced"] = feats["is_forced"]
    df["is_unforced"] = feats["is_unforced"]
    df["rally_count"] = feats["rally_count"]

    # Ret : le retourneur est l'autre joueur que le serveur (1 <-> 2).
    if "Svr" in df.columns:
        df["Ret"] = 3 - df["Svr"]
        # Le serveur gagne si le vainqueur du point est le serveur.
        if "PtWinner" in df.columns:
            df["is_svr_winner"] = (df["PtWinner"] == df["Svr"]).astype("Int64")

    return df


def encode_action(shot: dict) -> dict:
    """Normalise un coup décodé en action structurée (CLAUDE.md §9).

    Note : la projection fine sur la grille de zones (§7) nécessite des données
    de tracking indisponibles en Phase 0 ; `target_zone` reste donc grossier
    (dérivé de direction + profondeur) et sera affiné en Phase 1-2.

    Args:
        shot: événement de coup issu de `parse_sequence`.

    Returns:
        Action structurée : {shot_type, direction, depth, target_zone}.
    """
    direction = shot.get("direction")
    depth = shot.get("depth")
    # Zone grossière : combinaison direction/profondeur quand disponibles.
    if direction is None and depth is None:
        target_zone = None
    else:
        target_zone = f"{direction or '?'}/{depth or '?'}"

    return {
        "shot_type": shot.get("shot_type"),
        "direction": direction,
        "depth": depth,
        "target_zone": target_zone,
    }


def encode_rally(points: pd.DataFrame) -> pd.DataFrame:
    """Décode l'ensemble des échanges en un DataFrame long (une ligne par coup).

    Args:
        points: DataFrame point-par-point du MCP.

    Returns:
        DataFrame long : une ligne par coup, avec `match_id`, `Pt`, l'index du
        coup dans le point (`shot_index`, 0 = service), la séquence source
        (`serve` : "1st"/"2nd") et les attributs du coup décodé.
    """
    rows: list[dict] = []
    has_id = "match_id" in points.columns
    has_pt = "Pt" in points.columns

    for idx, row in points.iterrows():
        first = row.get("1st", "")
        second = row.get("2nd", "")
        first_in = (second or "").strip() == ""
        deciding = first if first_in else second
        source = "1st" if first_in else "2nd"

        events = parse_sequence(deciding)
        for shot_index, event in enumerate(events):
            prev_event = events[shot_index - 1] if shot_index > 0 else None
            rows.append(
                {
                    "match_id": row.get("match_id") if has_id else None,
                    "Pt": row.get("Pt") if has_pt else None,
                    "row_index": idx,
                    "serve": source,
                    "shot_index": shot_index,
                    "off_def_band": classify_off_def_band(event, prev_event),
                    **event,
                }
            )

    return pd.DataFrame(rows)
