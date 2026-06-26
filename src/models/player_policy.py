"""Profil décisionnel du joueur : profils situationnels (J6) et policy π_p (J7).

DEUX niveaux, dans l'ordre de la roadmap Phase 1 :

- J6 — PROFILS SITUATIONNELS AGRÉGÉS (implémenté ici). Sur les seules données
  MCP (sans tracking), on agrège les tendances observables d'un joueur :
    * directions de service par côté (Deuce / Avantage) et par balle (1er/2e) ;
    * patterns en échange (type de coup × direction) ;
  chaque tendance étant annotée de sa TAILLE D'ÉCHANTILLON (n). Ces tables
  alimentent le Bloc 1 du rapport pré-match (profil décisionnel de l'adversaire).

- J7 — POLICY π_p(a | s) par behavioral cloning (squelette `fit_policy` /
  `PlayerPolicy`, à implémenter au jalon suivant).

Attribution des coups : dans un point, le coup d'index 0 est le service (frappé
par le serveur), l'index 1 le retour (retourneur), puis l'alternance se poursuit
(index pair = serveur, impair = retourneur). Le côté de service (Deuce/Avantage)
est déduit de la parité du nombre de points déjà joués dans le jeu.

LIMITE PHASE 1 (sans tracking) : on connaît la DIRECTION visée d'un coup, pas la
ZONE D'ORIGINE précise du frappeur. Les « patterns depuis chaque zone » sont donc
approximés par la sélection de coup (type × direction) ; l'origine fine viendra
avec les données de tracking (J8).

Voir CLAUDE.md §2 (Bloc 1), §5.4 (π_p), §7 (zones), §9 (états).

Jalon : J6 — Profils situationnels agrégés ; J7 — Policy π_p (préparé).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import encoder, score_parser

# Côtés de service.
SERVE_SIDES = ("deuce", "ad")


# --------------------------------------------------------------------------
# J6 — Annotation des coups (qui frappe quoi, dans quel contexte)
# --------------------------------------------------------------------------

def attach_player_identity(points: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Ajoute l'identité des joueurs (serveur / retourneur) à des points.

    Joint les points aux métadonnées de match pour récupérer les noms
    canoniques de Player1/Player2, puis dérive `server_name`/`returner_name`
    selon la colonne `Svr`.

    Args:
        points: DataFrame point-par-point (colonnes `match_id`, `Svr`).
        matches: métadonnées de match (`load_matches`), colonnes `match_id`,
            `Player 1`, `Player 2`.

    Returns:
        Copie de `points` enrichie de `player1`, `player2`, `server_name`,
        `returner_name`. Les noms inconnus (match absent des métadonnées) sont
        laissés à NaN.
    """
    # Dédoublonnage des métadonnées : un `match_id` doit mapper un seul couple
    # de joueurs (sinon le merge dupliquerait des points).
    meta = (
        matches[["match_id", "Player 1", "Player 2"]]
        .drop_duplicates(subset="match_id")
        .rename(columns={"Player 1": "player1", "Player 2": "player2"})
    )
    # Merge en préservant l'index d'origine des points.
    df = points.reset_index().merge(meta, on="match_id", how="left").set_index("index")
    df.index.name = points.index.name

    svr = pd.to_numeric(df["Svr"], errors="coerce")
    df["server_name"] = np.where(svr == 1, df["player1"], df["player2"])
    df["returner_name"] = np.where(svr == 1, df["player2"], df["player1"])
    return df


def _serve_side(srv_pts: pd.Series, ret_pts: pd.Series) -> np.ndarray:
    """Déduit le côté de service (deuce/ad) de la parité des points joués.

    Le 1er point d'un jeu (0 point joué) se sert côté Deuce ; le côté alterne
    ensuite à chaque point. La parité du total de points joués suffit (elle est
    indépendante de l'orientation serveur).

    Args:
        srv_pts: points du serveur (entiers, sortie de `encode_states`).
        ret_pts: points du retourneur.

    Returns:
        Tableau de chaînes "deuce" / "ad".
    """
    total = pd.to_numeric(srv_pts, errors="coerce").fillna(0) + pd.to_numeric(
        ret_pts, errors="coerce"
    ).fillna(0)
    return np.where(total % 2 == 0, "deuce", "ad")


def build_shot_table(points: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Construit un DataFrame long « un coup par ligne » annoté du frappeur.

    Combine le décodage des échanges (`encoder.encode_rally`), le contexte de
    score (`score_parser.encode_states`) et l'identité des joueurs pour produire,
    pour chaque coup : qui l'a frappé, son rôle (serveur/retourneur), le type et
    la direction du coup, et le contexte de point (côté de service, balle 1er/2e,
    tie-break).

    Args:
        points: DataFrame point-par-point du MCP.
        matches: métadonnées de match (`load_matches`).

    Returns:
        DataFrame long, colonnes : match_id, Pt, shot_index, hitter, role
        ("server"/"returner"), shot_type, direction, depth, ending, serve_num
        ("1st"/"2nd", balle du point), serve_side ("deuce"/"ad"), is_tiebreak.
    """
    if len(points) == 0:
        return pd.DataFrame(
            columns=[
                "match_id", "Pt", "shot_index", "hitter", "role", "shot_type",
                "direction", "depth", "ending", "serve_num", "serve_side",
                "is_tiebreak",
            ]
        )

    # Contexte de point (aligné sur l'index de `points`).
    ctx = score_parser.encode_states(points)
    named = attach_player_identity(points, matches)
    point_ctx = pd.DataFrame(
        {
            "row_index": points.index,
            "server_name": named["server_name"].to_numpy(),
            "returner_name": named["returner_name"].to_numpy(),
            "serve_side": _serve_side(ctx["srv_pts"], ctx["ret_pts"]),
            "is_tiebreak": ctx["is_tiebreak"].to_numpy(),
        }
    )

    # Coups décodés (format long), puis jointure sur l'index de point.
    rally = encoder.encode_rally(points)
    if len(rally) == 0:
        return pd.DataFrame(
            columns=[
                "match_id", "Pt", "shot_index", "hitter", "role", "shot_type",
                "direction", "depth", "ending", "serve_num", "serve_side",
                "is_tiebreak",
            ]
        )
    shots = rally.merge(point_ctx, on="row_index", how="left")

    # Index pair (0, 2, ...) = serveur ; impair = retourneur.
    is_server_shot = shots["shot_index"] % 2 == 0
    shots["hitter"] = np.where(
        is_server_shot, shots["server_name"], shots["returner_name"]
    )
    shots["role"] = np.where(is_server_shot, "server", "returner")
    shots = shots.rename(columns={"serve": "serve_num"})

    return shots[
        [
            "match_id", "Pt", "shot_index", "hitter", "role", "shot_type",
            "direction", "depth", "ending", "serve_num", "serve_side",
            "is_tiebreak",
        ]
    ].reset_index(drop=True)


# --------------------------------------------------------------------------
# J6 — Profils agrégés (service, échange)
# --------------------------------------------------------------------------

def _frequency_table(
    sub: pd.DataFrame, group_cols: list[str], value_col: str, min_samples: int
) -> pd.DataFrame:
    """Construit une table fréquence + effectif d'une variable par groupe.

    Pour chaque combinaison de `group_cols`, calcule la distribution de
    `value_col` : effectif `n`, total du groupe `n_group`, fréquence `freq`.

    Args:
        sub: sous-ensemble de coups déjà filtré.
        group_cols: colonnes définissant le contexte (ex: côté, balle).
        value_col: variable dont on veut la distribution (ex: direction).
        min_samples: effectif minimal du groupe pour le conserver.

    Returns:
        DataFrame trié, colonnes : group_cols + [value_col, n, n_group, freq].
    """
    work = sub.dropna(subset=[value_col]).copy()
    if len(work) == 0:
        return pd.DataFrame(columns=group_cols + [value_col, "n", "n_group", "freq"])

    counts = (
        work.groupby(group_cols + [value_col], dropna=False)
        .size()
        .reset_index(name="n")
    )
    totals = work.groupby(group_cols, dropna=False).size().reset_index(name="n_group")
    out = counts.merge(totals, on=group_cols, how="left")
    out = out[out["n_group"] >= min_samples]
    out["freq"] = out["n"] / out["n_group"]
    return out.sort_values(group_cols + ["freq"], ascending=[True] * len(group_cols) + [False]).reset_index(
        drop=True
    )


def serve_direction_profile(
    shots: pd.DataFrame, player: str | None = None, min_samples: int = 1
) -> pd.DataFrame:
    """Tendances directionnelles de service par côté et par balle.

    Args:
        shots: table de coups (`build_shot_table`).
        player: nom du joueur à profiler ; tous les serveurs si None.
        min_samples: effectif minimal d'un contexte (côté × balle) pour le garder.

    Returns:
        DataFrame : serve_side, serve_num, direction (wide/body/t/unknown), n,
        n_group, freq. `freq` = part de cette direction dans le contexte.
    """
    serves = shots[shots["shot_index"] == 0]
    if player is not None:
        serves = serves[serves["hitter"] == player]
    return _frequency_table(
        serves, ["serve_side", "serve_num"], "direction", min_samples
    )


def rally_direction_profile(
    shots: pd.DataFrame, player: str | None = None, min_samples: int = 1
) -> pd.DataFrame:
    """Patterns en échange : direction visée par type de coup.

    Exclut le service (index 0) et le retour (index 1) pour ne garder que les
    coups d'échange « installés ». L'origine fine (zone du frappeur) n'est pas
    disponible sans tracking ; on profile donc la sélection type × direction.

    Args:
        shots: table de coups (`build_shot_table`).
        player: nom du joueur à profiler ; tous les frappeurs si None.
        min_samples: effectif minimal d'un type de coup pour le garder.

    Returns:
        DataFrame : shot_type, direction (fh_side/middle/bh_side), n, n_group,
        freq (part de cette direction pour ce type de coup).
    """
    rally = shots[shots["shot_index"] >= 2]
    if player is not None:
        rally = rally[rally["hitter"] == player]
    return _frequency_table(rally, ["shot_type"], "direction", min_samples)


@dataclass
class PlayerProfile:
    """Profil situationnel agrégé d'un joueur (J6).

    Attributes:
        player: nom canonique du joueur.
        n_serves: nombre de services frappés observés.
        n_rally_shots: nombre de coups d'échange observés.
        serve: table directionnelle de service (`serve_direction_profile`).
        rally: table de patterns en échange (`rally_direction_profile`).
    """

    player: str
    n_serves: int
    n_rally_shots: int
    serve: pd.DataFrame
    rally: pd.DataFrame


def build_profile(
    points: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    min_samples: int = 1,
) -> PlayerProfile:
    """Assemble le profil situationnel complet d'un joueur.

    Args:
        points: DataFrame point-par-point (idéalement déjà restreint aux matchs
            du joueur pour la performance).
        matches: métadonnées de match (`load_matches`).
        player: nom canonique du joueur (tel qu'en `Player 1`/`Player 2`).
        min_samples: seuil d'effectif transmis aux tables de profil.

    Returns:
        `PlayerProfile` rassemblant tables de service et d'échange + effectifs.
    """
    shots = build_shot_table(points, matches)
    own = shots[shots["hitter"] == player]
    n_serves = int((own["shot_index"] == 0).sum())
    n_rally = int((own["shot_index"] >= 2).sum())
    return PlayerProfile(
        player=player,
        n_serves=n_serves,
        n_rally_shots=n_rally,
        serve=serve_direction_profile(shots, player, min_samples),
        rally=rally_direction_profile(shots, player, min_samples),
    )


# --------------------------------------------------------------------------
# J7 — Policy π_p(a | s) par behavioral cloning (squelette, jalon suivant)
# --------------------------------------------------------------------------

def fit_policy(player_actions: pd.DataFrame) -> "PlayerPolicy":
    """Apprend la policy d'un joueur par behavioral cloning.

    Args:
        player_actions: DataFrame des paires (état, action) observées pour le
            joueur.

    Returns:
        Objet `PlayerPolicy` entraîné.
    """
    raise NotImplementedError


class PlayerPolicy:
    """Policy décisionnelle d'un joueur estimée sur son historique.

    Encapsule π_p(a | s) et permet d'interroger la distribution d'actions du
    joueur dans une situation donnée.
    """

    def __init__(self, player_id: str) -> None:
        """Initialise une policy vide pour un joueur.

        Args:
            player_id: identifiant du joueur (nom canonique MCP).
        """
        raise NotImplementedError

    def action_distribution(self, state: dict) -> dict:
        """Retourne la distribution de probabilité des actions dans un état.

        Args:
            state: état de Markov / situationnel (CLAUDE.md §9).

        Returns:
            Dictionnaire {action: probabilité} sommant à 1.
        """
        raise NotImplementedError
