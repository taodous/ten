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
        ("server"/"returner"), shot_type, direction, depth, position
        (approach/net/baseline), ending, off_def_band (bande ordinale
        offensive/défensive, J17), serve_num ("1st"/"2nd", balle du point),
        serve_side ("deuce"/"ad"), is_tiebreak.
    """
    if len(points) == 0:
        return pd.DataFrame(
            columns=[
                "match_id", "Pt", "shot_index", "hitter", "role",
                "server_name", "returner_name", "shot_type",
                "direction", "depth", "position", "ending", "off_def_band",
                "serve_num", "serve_side", "is_tiebreak",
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
                "match_id", "Pt", "shot_index", "hitter", "role",
                "server_name", "returner_name", "shot_type",
                "direction", "depth", "position", "ending", "off_def_band",
                "serve_num", "serve_side", "is_tiebreak",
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
            "match_id", "Pt", "shot_index", "hitter", "role",
            "server_name", "returner_name", "shot_type",
            "direction", "depth", "position", "ending", "off_def_band",
            "serve_num", "serve_side", "is_tiebreak",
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
# J7 — Policy π_p(a | s) par behavioral cloning
# --------------------------------------------------------------------------
#
# π_p(a | s) = P(le joueur p choisit l'action a dans la situation s), estimée par
# clonage du comportement (behavioral cloning) sur l'historique du joueur. Deux
# difficultés traitées :
#   1. RARETÉ — un joueur a peu d'observations dans certains contextes. On lisse
#      la distribution du joueur vers une PRIORI (politique de population) avec
#      une force `alpha` (pseudo-effectifs) : priori de Dirichlet à mesure de base
#      = population. Beaucoup de données → fréquences du joueur ; peu → population.
#   2. CONTEXTES INCONNUS — une situation jamais vue retombe sur la priori.
#
# Lissage (par contexte c, action a) :
#   population : p_pop(a|c) = (n_c(a) + beta·m(a)) / (N_c + beta),  m = marginale (Laplace)
#   joueur     : p_pl(a|c)  = (n_c^p(a) + alpha·p_pop(a|c)) / (N_c^p + alpha)
# Toutes les probabilités sont strictement positives (log-loss bien définie).

# Vocabulaires d'actions par type de décision (ordre canonique).
SERVE_DIR_VOCAB = ("wide", "body", "t")
RALLY_DIR_VOCAB = ("fh_side", "middle", "bh_side")


def serve_decisions(shots: pd.DataFrame) -> pd.DataFrame:
    """Extrait les décisions de DIRECTION DE SERVICE (paires contexte/action).

    Args:
        shots: table de coups (`build_shot_table`).

    Returns:
        DataFrame : match_id, hitter, contexte (serve_side, serve_num),
        action (direction ∈ SERVE_DIR_VOCAB). Les services de direction inconnue
        sont écartés.
    """
    s = shots[(shots["shot_index"] == 0) & shots["direction"].isin(SERVE_DIR_VOCAB)]
    return s[["match_id", "hitter", "serve_side", "serve_num", "direction"]].copy()


def rally_decisions(shots: pd.DataFrame) -> pd.DataFrame:
    """Extrait les décisions de DIRECTION EN ÉCHANGE (coups de fond).

    Args:
        shots: table de coups (`build_shot_table`).

    Returns:
        DataFrame : match_id, hitter, contexte (shot_type), action
        (direction ∈ RALLY_DIR_VOCAB). Coups de fond uniquement (CD / revers).
    """
    r = shots[
        (shots["shot_index"] >= 2)
        & shots["shot_type"].isin(["forehand", "backhand"])
        & shots["direction"].isin(RALLY_DIR_VOCAB)
    ]
    return r[["match_id", "hitter", "shot_type", "direction"]].copy()


class BCPolicy:
    """Policy décisionnelle π(a | contexte) apprise par behavioral cloning.

    Estime une distribution d'actions par contexte, lissée vers une priori
    (population, ou marginale par défaut). Sert aussi bien de politique de
    population que de politique joueur (selon les `events` d'entraînement et la
    priori fournie à `fit`).
    """

    def __init__(
        self,
        context_cols: list[str],
        action_col: str,
        actions: tuple[str, ...],
        alpha: float = 10.0,
    ) -> None:
        """Initialise une policy non entraînée.

        Args:
            context_cols: colonnes définissant le contexte s.
            action_col: colonne de l'action a.
            actions: vocabulaire ordonné des actions possibles.
            alpha: force de lissage (pseudo-effectifs) vers la priori.
        """
        self.context_cols = list(context_cols)
        self.action_col = action_col
        self.actions = list(actions)
        self.alpha = float(alpha)
        self._idx = {a: i for i, a in enumerate(self.actions)}
        self.marginal_: np.ndarray | None = None
        self.context_: dict[tuple, np.ndarray] = {}
        self.prior_: "BCPolicy | None" = None

    def fit(self, events: pd.DataFrame, prior: "BCPolicy | None" = None) -> "BCPolicy":
        """Entraîne la policy sur des paires (contexte, action).

        Args:
            events: DataFrame des décisions observées (colonnes `context_cols`
                et `action_col`).
            prior: politique de référence (population) servant de mesure de base
                au lissage ; si None, la marginale lissée (Laplace) est utilisée.

        Returns:
            La policy entraînée (`self`).
        """
        self.prior_ = prior
        k = len(self.actions)

        # Marginale (Laplace) — toujours strictement positive.
        counts = np.ones(k)
        for a, n in events[self.action_col].value_counts().items():
            if a in self._idx:
                counts[self._idx[a]] += n
        self.marginal_ = counts / counts.sum()

        # Distribution lissée par contexte.
        self.context_ = {}
        if len(events):
            for ctx, series in events.groupby(self.context_cols, dropna=False)[self.action_col]:
                ctx = ctx if isinstance(ctx, tuple) else (ctx,)
                n = np.zeros(k)
                for a, c in series.value_counts().items():
                    if a in self._idx:
                        n[self._idx[a]] += c
                base = self._prior_dist(ctx)
                self.context_[ctx] = (n + self.alpha * base) / (n.sum() + self.alpha)
        return self

    def _prior_dist(self, ctx: tuple) -> np.ndarray:
        """Distribution a priori pour un contexte (population ou marginale)."""
        if self.prior_ is None:
            return self.marginal_
        return self.prior_.proba_vec(ctx)

    def proba_vec(self, ctx: tuple) -> np.ndarray:
        """Vecteur de probabilités d'actions pour un contexte (ordre `actions`)."""
        if ctx in self.context_:
            return self.context_[ctx]
        return self._prior_dist(ctx)  # contexte inconnu -> priori

    def action_distribution(self, state: dict) -> dict:
        """Distribution {action: probabilité} dans une situation donnée.

        Args:
            state: dict situationnel contenant au moins les clés `context_cols`.

        Returns:
            Dictionnaire {action: probabilité} sommant à 1.
        """
        ctx = tuple(state[c] for c in self.context_cols)
        return dict(zip(self.actions, self.proba_vec(ctx)))

    def chosen_proba(self, events: pd.DataFrame) -> np.ndarray:
        """Probabilité attribuée à l'action RÉELLEMENT choisie de chaque ligne.

        Args:
            events: décisions observées (contexte + action).

        Returns:
            Tableau des probabilités de l'action choisie (lignes à action hors
            vocabulaire écartées).
        """
        a_idx = events[self.action_col].map(self._idx)
        keep = a_idx.notna().to_numpy()
        ev = events[keep]
        a_idx = a_idx[keep].astype(int).to_numpy()
        if len(ev) == 0:
            return np.array([])
        ctxs = list(zip(*[ev[c].to_numpy() for c in self.context_cols]))
        cache: dict[tuple, np.ndarray] = {}
        probs = np.empty(len(ev))
        for i, ctx in enumerate(ctxs):
            v = cache.get(ctx)
            if v is None:
                v = self.proba_vec(ctx)
                cache[ctx] = v
            probs[i] = v[a_idx[i]]
        return probs

    def log_loss(self, events: pd.DataFrame) -> float:
        """Log-loss moyenne de la policy sur un ensemble de décisions.

        Args:
            events: décisions observées (contexte + action).

        Returns:
            Moyenne de -log p(action choisie | contexte) ; NaN si aucune décision.
        """
        p = self.chosen_proba(events)
        if len(p) == 0:
            return float("nan")
        return float(-np.mean(np.log(np.clip(p, 1e-12, 1.0))))


def fit_population_policy(
    events: pd.DataFrame,
    context_cols: list[str],
    action_col: str,
    actions: tuple[str, ...],
    alpha: float = 10.0,
) -> BCPolicy:
    """Apprend la policy de POPULATION (tous joueurs confondus).

    Args:
        events: décisions de tous les joueurs.
        context_cols: colonnes de contexte.
        action_col: colonne d'action.
        actions: vocabulaire d'actions.
        alpha: lissage vers la marginale.

    Returns:
        Policy de population entraînée.
    """
    return BCPolicy(context_cols, action_col, actions, alpha).fit(events, prior=None)


def fit_policy(
    events: pd.DataFrame,
    population: BCPolicy,
    alpha: float = 10.0,
) -> BCPolicy:
    """Apprend la policy d'un joueur, lissée vers la policy de population.

    Args:
        events: décisions du joueur (déjà filtrées sur `hitter`).
        population: policy de population (priori du lissage).
        alpha: force du lissage vers la population.

    Returns:
        Policy joueur π_p entraînée.
    """
    pol = BCPolicy(population.context_cols, population.action_col, population.actions, alpha)
    return pol.fit(events, prior=population)


def evaluate_player_policy(
    decisions: pd.DataFrame,
    player: str,
    actions: tuple[str, ...],
    context_cols: list[str],
    action_col: str = "direction",
    alpha: float = 10.0,
    test_frac: float = 0.25,
    seed: int = 42,
) -> dict:
    """Valide π_p hors-échantillon contre la policy de population (split par match).

    Protocole anti-fuite : les matchs sont scindés train/test ; la population est
    estimée sur le train (tous joueurs), la policy joueur sur le train du joueur,
    et les deux sont évaluées sur les décisions TEST du joueur.

    Args:
        decisions: table de décisions (`serve_decisions` / `rally_decisions`),
            avec `match_id`, `hitter`, `context_cols`, `action_col`.
        player: joueur à valider.
        actions: vocabulaire d'actions.
        context_cols: colonnes de contexte.
        action_col: colonne d'action.
        alpha: force de lissage.
        test_frac: proportion de matchs en test.
        seed: graine du split.

    Returns:
        Dict : player, n_train, n_test, logloss_population, logloss_player, gain
        (= logloss_population - logloss_player ; positif = π_p meilleure).
    """
    rng = np.random.RandomState(seed)
    mids = np.array(decisions["match_id"].dropna().unique(), dtype=object)
    rng.shuffle(mids)
    cut = int((1.0 - test_frac) * len(mids))
    train_ids, test_ids = set(mids[:cut]), set(mids[cut:])

    train = decisions[decisions["match_id"].isin(train_ids)]
    test_player = decisions[
        decisions["match_id"].isin(test_ids) & (decisions["hitter"] == player)
    ]

    population = fit_population_policy(train, context_cols, action_col, actions, alpha)
    player_pol = fit_policy(train[train["hitter"] == player], population, alpha)

    ll_pop = population.log_loss(test_player)
    ll_pl = player_pol.log_loss(test_player)
    return {
        "player": player,
        "n_train": int((train["hitter"] == player).sum()),
        "n_test": len(test_player),
        "logloss_population": ll_pop,
        "logloss_player": ll_pl,
        "gain": (ll_pop - ll_pl) if (ll_pop == ll_pop and ll_pl == ll_pl) else float("nan"),
    }


# --------------------------------------------------------------------------
# J18 — Taxonomie de palette tennistique (ADR-004 §2)
# --------------------------------------------------------------------------
#
# Au-delà du couple CD/revers de fond, on catégorise chaque coup selon DEUX axes :
#   - game_phase  : où en est le point (service, retour, défense, neutre,
#                   construction/agression, transition/approche, filet) ;
#   - skill_type  : quelle compétence est sollicitée (service, retour, CD de fond,
#                   revers de fond, slice, volée, smash, amorti, lob, approche,
#                   passing).
# Reconstruit depuis le type de coup MCP, le marqueur de position, la bande
# offensive/défensive (J17) et le contexte de séquence (coup reçu précédent).

GAME_PHASES = (
    "service", "retour", "defense", "neutre", "construction", "transition", "filet",
)
SKILL_TYPES = (
    "service", "retour", "cd_fond", "revers_fond", "slice", "volee", "smash",
    "amorti", "lob", "approche", "passing", "autre",
)

# Familles de types de coups MCP (cf. encoder.SHOT_TYPES).
_VOLLEY_TYPES = {
    "volley", "backhand_volley", "forehand_halfvolley", "backhand_halfvolley",
    "forehand_swinging_volley", "backhand_swinging_volley",
}
_SMASH_TYPES = {"overhead", "backhand_overhead"}
_LOB_TYPES = {"lob", "backhand_lob"}
_DROP_TYPES = {"forehand_dropshot", "backhand_dropshot"}
_SLICE_TYPES = {"forehand_slice", "backhand_slice"}


def _game_phase(off_def_band: str, position: str | None, shot_index: int) -> str:
    """Phase de jeu d'un coup depuis sa bande off/déf et sa position."""
    if shot_index == 0:
        return "service"
    if shot_index == 1:
        return "retour"
    if off_def_band == "filet":
        return "filet"
    if off_def_band == "dans_le_court":
        # Monter (approche) = transition ; sinon prise d'initiative au fond.
        return "transition" if position == "approach" else "construction"
    if off_def_band == "repousse":
        return "defense"
    return "neutre"


def _skill_type(
    shot_type: str, position: str | None, shot_index: int, prev_off_def_band: str | None
) -> str:
    """Compétence sollicitée par un coup depuis son type et son contexte."""
    if shot_index == 0:
        return "service"
    if shot_index == 1:
        return "retour"
    if shot_type in _VOLLEY_TYPES:
        return "volee"
    if shot_type in _SMASH_TYPES:
        return "smash"
    if shot_type in _LOB_TYPES:
        return "lob"
    if shot_type in _DROP_TYPES:
        return "amorti"
    if shot_type in _SLICE_TYPES:
        return "slice"
    if shot_type in ("forehand", "backhand"):
        if position == "approach":
            return "approche"
        if prev_off_def_band == "filet":      # adversaire monté -> coup de passing
            return "passing"
        return "cd_fond" if shot_type == "forehand" else "revers_fond"
    return "autre"


def shot_palette(
    shot_type: str,
    position: str | None,
    off_def_band: str,
    shot_index: int,
    prev_off_def_band: str | None = None,
) -> tuple[str, str]:
    """Classe un coup en (phase de jeu, type de compétence) — ADR-004 §2 (J18).

    Args:
        shot_type: type de coup décodé (`encoder.SHOT_TYPES`).
        position: marqueur de position (approach/net/baseline ou None).
        off_def_band: bande offensive/défensive du coup (J17).
        shot_index: index du coup dans le point (0 = service).
        prev_off_def_band: bande du coup PRÉCÉDENT (adverse), pour détecter le
            passing (adversaire au filet).

    Returns:
        Tuple (game_phase, skill_type).
    """
    return (
        _game_phase(off_def_band, position, shot_index),
        _skill_type(shot_type, position, shot_index, prev_off_def_band),
    )


_PALETTE_COLS = ["shot_type", "position", "off_def_band", "shot_index"]


def add_palette(shots: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les colonnes `game_phase` et `skill_type` à une table de coups (J18).

    Args:
        shots: table de coups (`build_shot_table`) avec au moins `match_id`, `Pt`,
            `shot_index`, `shot_type`, `position`, `off_def_band`.

    Returns:
        Copie triée de `shots` enrichie de `game_phase` et `skill_type`.
    """
    if len(shots) == 0:
        return shots.assign(game_phase=pd.Series(dtype=object), skill_type=pd.Series(dtype=object))
    df = shots.sort_values(["match_id", "Pt", "shot_index"]).copy()
    # Bande du coup précédent DANS LE MÊME POINT (coup adverse) -> détection passing.
    df["prev_off_def_band"] = df.groupby(["match_id", "Pt"])["off_def_band"].shift(1)
    palette = [
        shot_palette(st, pos, band, idx, prev)
        for st, pos, band, idx, prev in zip(
            df["shot_type"], df["position"], df["off_def_band"],
            df["shot_index"], df["prev_off_def_band"],
        )
    ]
    df["game_phase"] = [p for p, _ in palette]
    df["skill_type"] = [s for _, s in palette]
    return df.drop(columns="prev_off_def_band")


def palette_profile(
    shots: pd.DataFrame, player: str | None = None, min_samples: int = 1
) -> pd.DataFrame:
    """Profil de palette d'un joueur : fréquence de chaque compétence par phase (J18).

    Args:
        shots: table de coups (`build_shot_table`).
        player: joueur à profiler ; tous les frappeurs si None.
        min_samples: effectif minimal d'une phase pour la conserver.

    Returns:
        DataFrame : game_phase, skill_type, n, n_group (coups de la phase), freq
        (part de la compétence dans la phase).
    """
    pal = add_palette(shots)
    if player is not None:
        pal = pal[pal["hitter"] == player]
    return _frequency_table(pal, ["game_phase"], "skill_type", min_samples)
