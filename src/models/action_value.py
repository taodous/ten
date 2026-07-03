"""Modèle de valeur d'action V(a | s) — fondation de Shot_IQ (J8).

V(a | s) = valeur d'une action `a` (direction visée) dans un contexte `s`
(côté/balle de service, type de coup...), définie comme la probabilité que le
FRAPPEUR gagne finalement le point lorsqu'il joue cette action dans ce contexte :

    V(a | s) = P(le frappeur gagne le point | action a, contexte s)

C'est une valeur d'action de POPULATION (moyenne sur tous les joueurs) : « à quel
point cette direction est-elle payante en moyenne dans cette situation ». Le coût
décisionnel d'un joueur (Shot_IQ, J9) se mesurera ensuite par l'écart entre la
meilleure action de son répertoire et l'action choisie :
    Shot_IQ_t = max_{a ∈ support(π_p)} V(a | s) − V(a_chosen | s)

ANTI-FUITE (ADR-001, CLAUDE.md §12). L'issue du coup ne doit PAS contaminer la
valeur de l'action choisie, sinon Shot_IQ devient circulaire (un winner aurait par
construction la valeur maximale). On l'évite de deux façons :
  - V(a | s) est une MOYENNE sur de nombreux points, pas l'issue d'un point isolé ;
  - `cross_val_values` estime la valeur d'un point à partir d'un modèle entraîné
    sur les AUTRES matchs (validation croisée par match) : un point n'entre jamais
    dans l'estimation de sa propre valeur d'action.

RARETÉ. Les cellules (contexte × action) peu peuplées sont rétrécies (shrinkage
empirique de type Bayes) vers la moyenne du contexte, elle-même rétrécie vers la
moyenne globale. Toutes les valeurs restent dans [0, 1].

Jalon : J8 — Modèle de valeur d'action V(a | s).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import player_policy as pp

# Cible binaire : le frappeur a-t-il gagné le point.
TARGET = "striker_won"


# --------------------------------------------------------------------------
# Construction des paires (contexte, action, issue) par coup
# --------------------------------------------------------------------------

def attach_outcome(shots: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Ajoute l'issue du point (`striker_won`) à une table de coups.

    Args:
        shots: table de coups (`player_policy.build_shot_table`), avec `role`.
        points: DataFrame point-par-point (colonnes `match_id`, `Pt`, `Svr`,
            `PtWinner`).

    Returns:
        Copie de `shots` enrichie de `server_won` (le serveur a gagné le point)
        et `striker_won` (le frappeur du coup a gagné le point), en [0, 1] ou NaN.
    """
    out = points[["match_id", "Pt", "Svr", "PtWinner"]].drop_duplicates(
        ["match_id", "Pt"]
    ).copy()
    svr = pd.to_numeric(out["Svr"], errors="coerce")
    win = pd.to_numeric(out["PtWinner"], errors="coerce")
    out["server_won"] = np.where(svr.notna() & win.notna(), (win == svr).astype(float), np.nan)

    merged = shots.merge(out[["match_id", "Pt", "server_won"]], on=["match_id", "Pt"], how="left")
    # Le frappeur gagne = le serveur gagne (s'il sert) sinon l'inverse.
    merged["striker_won"] = np.where(
        merged["role"] == "server", merged["server_won"], 1.0 - merged["server_won"]
    )
    return merged


def serve_value_events(shots_out: pd.DataFrame) -> pd.DataFrame:
    """Décisions de service avec issue, pour estimer V(direction | côté, balle)."""
    s = shots_out[
        (shots_out["shot_index"] == 0) & shots_out["direction"].isin(pp.SERVE_DIR_VOCAB)
    ]
    return s[
        ["match_id", "Pt", "hitter", "serve_side", "serve_num", "direction", TARGET]
    ].dropna(subset=[TARGET]).copy()


# Contexte d'échange ENRICHI (J19, ADR-004 §4). On NE crée PAS de nouvel
# estimateur : ces colonnes sont passées en `context_cols` à `ActionValueModel`.
# La « zone d'origine » fine exige du tracking (ADR-002) ; on l'approxime par
# l'aile (`shot_type`, CD/revers = côté du corps) croisée à la bande off/déf
# (`off_def_band`, profondeur/position de contact). `game_phase` = phase du point
# (J18) ; `importance` = pression du point (binaire haute/basse).
RALLY_CONTEXT = ["shot_type", "off_def_band", "game_phase", "importance"]
_RALLY_EVENT_COLS = ["match_id", "Pt", "hitter"] + RALLY_CONTEXT + ["direction", TARGET]


def rally_value_events(
    shots_out: pd.DataFrame, points: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Décisions d'échange avec issue et CONTEXTE ENRICHI, pour V(direction | contexte).

    Conditionne V(a|s) sur (origine via shot_type × off_def_band, phase de jeu,
    importance) — ADR-004 §4. L'estimateur reste `ActionValueModel` générique :
    on lui passera `context_cols=RALLY_CONTEXT`. L'anti-fuite (CV par match) est
    inchangée — ces colonnes ne contiennent pas l'issue.

    Args:
        shots_out: table de coups avec issue (`attach_outcome`), incluant
            `off_def_band` (J17) et `position` (pour `add_palette`).
        points: points point-par-point (pour l'importance/pression) ; si None,
            l'importance vaut "low" partout.

    Returns:
        DataFrame : match_id, Pt, hitter, RALLY_CONTEXT, direction, striker_won.
    """
    pal = pp.add_palette(shots_out)        # ajoute game_phase (J18)
    r = pal[
        (pal["shot_index"] >= 2)
        & pal["shot_type"].isin(["forehand", "backhand"])
        & pal["direction"].isin(pp.RALLY_DIR_VOCAB)
    ].copy()
    if len(r) == 0:
        return pd.DataFrame(columns=_RALLY_EVENT_COLS)

    if points is not None:
        # Import différé : shot_quality importe action_value (cycle au load sinon).
        from src.models import shot_quality

        pr = shot_quality.point_pressure(points)
        pr = pr.assign(match_id=points["match_id"].to_numpy(), Pt=points["Pt"].to_numpy())
        r = r.merge(pr[["match_id", "Pt", "high_pressure"]], on=["match_id", "Pt"], how="left")
        r["importance"] = np.where(r["high_pressure"].fillna(False), "high", "low")
    else:
        r["importance"] = "low"

    return r[_RALLY_EVENT_COLS].dropna(subset=[TARGET]).copy()


def _as_tuple(key) -> tuple:
    """Normalise une clé de groupby (scalaire ou tuple) en tuple."""
    return key if isinstance(key, tuple) else (key,)


# --------------------------------------------------------------------------
# Modèle de valeur d'action
# --------------------------------------------------------------------------

class ActionValueModel:
    """V(a | s) par shrinkage empirique (cellule → contexte → global).

    Pour chaque cellule (contexte c, action a) :
        m_c   = (Σ_c y + beta·g) / (N_c + beta)           # moyenne du contexte
        V(a|c) = (Σ_{c,a} y + alpha·m_c) / (N_{c,a} + alpha)
    où y = `striker_won`, g = moyenne globale. Les cellules/contextes rares sont
    tirés vers leur niveau supérieur ; toutes les valeurs sont dans [0, 1].

    `alpha=20, beta=50` (J37, `calibrate_alpha_beta`) : grid-search par
    validation croisée (Brier hors-échantillon) sur données réelles (service ET
    échange, 400 matchs) montre que le Brier varie de moins de 0.0001 pour
    `alpha ∈ [10, 320]` — et que la combinaison gagnante CHANGE selon la graine
    de répartition des plis (10, 40 ou 80 selon la graine testée), signe que ces
    écarts sont du bruit d'échantillonnage, pas un optimum réel. Les valeurs
    historiques sont donc CONSERVÉES, mais désormais justifiées par la donnée
    plutôt que choisies à vue (MATH_RIGOR.md §1, Efron & Morris 1975). Détail
    et grille complète : `docs/JOURNAL.md` J37.
    """

    def __init__(
        self,
        context_cols: list[str],
        action_col: str,
        actions: tuple[str, ...],
        target: str = TARGET,
        alpha: float = 20.0,
        beta: float = 50.0,
    ) -> None:
        """Initialise le modèle.

        Args:
            context_cols: colonnes définissant le contexte s.
            action_col: colonne de l'action a.
            actions: vocabulaire ordonné des actions.
            target: colonne d'issue binaire (frappeur gagne).
            alpha: force de shrinkage des cellules vers la moyenne du contexte
                (défaut 20 — justifié empiriquement, cf. docstring de classe).
            beta: force de shrinkage des contextes vers la moyenne globale
                (défaut 50 — idem).
        """
        self.context_cols = list(context_cols)
        self.action_col = action_col
        self.actions = list(actions)
        self.target = target
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.global_: float = 0.5
        self.context_mean_: dict[tuple, float] = {}
        self.value_: dict[tuple, float] = {}

    def fit(self, events: pd.DataFrame) -> "ActionValueModel":
        """Estime V(a | s) par shrinkage sur des décisions observées.

        Args:
            events: DataFrame des décisions (contexte + action + issue).

        Returns:
            Le modèle entraîné (`self`).
        """
        y = pd.to_numeric(events[self.target], errors="coerce")
        global_ = float(y.mean()) if len(y) else 0.5
        if not len(events):
            return self._apply_shrinkage(global_, {}, {})

        # Sommes/effectifs par contexte et par cellule (contexte × action).
        ctx_grp = events.groupby(self.context_cols, dropna=False)[self.target].agg(
            ["sum", "count"]
        )
        cell_grp = events.groupby(self.context_cols + [self.action_col], dropna=False)[
            self.target
        ].agg(["sum", "count"])
        ctx_counts = {_as_tuple(k): (r["sum"], r["count"]) for k, r in ctx_grp.iterrows()}
        cell_counts = {_as_tuple(k): (r["sum"], r["count"]) for k, r in cell_grp.iterrows()}
        return self._apply_shrinkage(global_, ctx_counts, cell_counts)

    def fit_cells(
        self, cells: pd.DataFrame, count_col: str = "n", rate_col: str = "win_rate"
    ) -> "ActionValueModel":
        """Estime V(a | s) depuis des cellules DÉJÀ agrégées (effectif + taux de succès).

        Variante de `fit` pour le cas où seules les proportions par cellule sont
        disponibles (moteur matchup, J39) plutôt que les décisions individuelles.
        Reproduit EXACTEMENT le shrinkage cellule → contexte → global : une cellule
        d'effectif `n` et de taux `p` contribue `p·n` succès sur `n` essais, comme
        si on dépliait ses décisions une à une (`win_rate` = moyenne = `k/n` ⇒
        `win_rate·n = k` exactement). Les cellules d'un même contexte sont d'abord
        cumulées pour la moyenne de contexte.

        Args:
            cells: DataFrame (context_cols + action_col + effectif + taux).
            count_col: colonne d'effectif de la cellule.
            rate_col: colonne du taux de succès de la cellule (dans [0, 1]).

        Returns:
            Le modèle entraîné (`self`).
        """
        if len(cells) == 0:
            return self._apply_shrinkage(0.5, {}, {})
        df = cells[self.context_cols + [self.action_col]].copy()
        df["_n"] = pd.to_numeric(cells[count_col], errors="coerce").to_numpy()
        df["_s"] = pd.to_numeric(cells[rate_col], errors="coerce").to_numpy() * df["_n"]
        tot = float(df["_n"].sum())
        global_ = float(df["_s"].sum() / tot) if tot > 0 else 0.5

        ctx_grp = df.groupby(self.context_cols, dropna=False)[["_s", "_n"]].sum()
        cell_grp = df.groupby(self.context_cols + [self.action_col], dropna=False)[
            ["_s", "_n"]
        ].sum()
        ctx_counts = {_as_tuple(k): (r["_s"], r["_n"]) for k, r in ctx_grp.iterrows()}
        cell_counts = {_as_tuple(k): (r["_s"], r["_n"]) for k, r in cell_grp.iterrows()}
        return self._apply_shrinkage(global_, ctx_counts, cell_counts)

    def _apply_shrinkage(
        self, global_: float, ctx_counts: dict, cell_counts: dict
    ) -> "ActionValueModel":
        """Applique le shrinkage à deux niveaux depuis des (somme, effectif) agrégés.

        Cœur partagé par `fit` (événements individuels) et `fit_cells` (cellules
        pré-agrégées) : les deux ne diffèrent que par la façon de calculer
        `global_`, `ctx_counts` et `cell_counts`. Ne pas dupliquer la formule.

        Args:
            global_: moyenne globale (cible ultime du shrinkage).
            ctx_counts: dict (tuple de contexte) -> (somme des succès, effectif).
            cell_counts: dict (tuple contexte + action) -> (somme, effectif).
        """
        self.global_ = global_
        self.context_mean_ = {
            ctx: (s + self.beta * global_) / (c + self.beta)
            for ctx, (s, c) in ctx_counts.items()
        }
        self.value_ = {}
        for key, (s, c) in cell_counts.items():
            ctx, action = key[:-1], key[-1]
            m_c = self.context_mean_.get(ctx, global_)
            self.value_[key] = (s + self.alpha * m_c) / (c + self.alpha)
        return self

    def value(self, context: tuple, action: str) -> float:
        """Valeur V(a | s) d'une action dans un contexte (repli si non vu)."""
        ctx = _as_tuple(context)
        cell = ctx + (action,)
        if cell in self.value_:
            return self.value_[cell]
        if ctx in self.context_mean_:    # action jamais vue dans ce contexte
            return self.context_mean_[ctx]
        return self.global_              # contexte inconnu

    def value_vec(self, context: tuple) -> np.ndarray:
        """Vecteur des V(a | s) pour toutes les actions du vocabulaire."""
        return np.array([self.value(context, a) for a in self.actions])


def fit_action_value(
    events: pd.DataFrame,
    context_cols: list[str],
    action_col: str,
    actions: tuple[str, ...],
    target: str = TARGET,
    alpha: float = 20.0,
    beta: float = 50.0,
) -> ActionValueModel:
    """Entraîne un `ActionValueModel` (raccourci)."""
    return ActionValueModel(
        context_cols, action_col, actions, target, alpha, beta
    ).fit(events)


def cross_val_values(
    events: pd.DataFrame,
    context_cols: list[str],
    action_col: str,
    actions: tuple[str, ...],
    target: str = TARGET,
    alpha: float = 20.0,
    beta: float = 50.0,
    n_folds: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Valeur HORS-ÉCHANTILLON de l'action choisie de chaque décision (anti-fuite).

    Les matchs sont répartis en `n_folds` plis ; la valeur d'une décision est
    prédite par un modèle entraîné sur les plis EXCLUANT son match. Un point
    n'entre donc jamais dans l'estimation de sa propre valeur d'action.

    Args:
        events: décisions (contexte + action + issue, avec `match_id`).
        context_cols, action_col, actions, target, alpha, beta: cf. modèle.
        n_folds: nombre de plis (par match).
        seed: graine d'affectation des plis.

    Returns:
        Tableau aligné sur `events` : V(a_chosen | s) estimée hors-échantillon.
    """
    ev = events.reset_index(drop=True)
    out = np.full(len(ev), np.nan)
    if len(ev) == 0:
        return out

    rng = np.random.RandomState(seed)
    mids = np.array(ev["match_id"].dropna().unique(), dtype=object)
    rng.shuffle(mids)
    fold_of = {m: i % n_folds for i, m in enumerate(mids)}
    fold = ev["match_id"].map(fold_of).to_numpy()

    ctx_arrays = [ev[c].to_numpy() for c in context_cols]
    act_arr = ev[action_col].to_numpy()

    for k in range(n_folds):
        test_idx = np.where(fold == k)[0]
        if len(test_idx) == 0:
            continue
        model = fit_action_value(
            ev[fold != k], context_cols, action_col, actions, target, alpha, beta
        )
        for i in test_idx:
            ctx = tuple(arr[i] for arr in ctx_arrays)
            out[i] = model.value(ctx, act_arr[i])
    return out


# --------------------------------------------------------------------------
# J33 — Diagnostics de calibration de V(a|s) : Brier score + reliability diagram
# --------------------------------------------------------------------------
#
# Une corrélation hors-échantillon modeste (0.22 à J8, 0.062 après enrichissement
# du contexte à J19) ne dit rien de la CALIBRATION : quand le modèle prédit 60%,
# le frappeur gagne-t-il vraiment ~60% du temps ? C'est la calibration, pas la
# corrélation, qui légitime la lecture d'un `edge` comme un point de probabilité
# (Brier 1950, docs/MATH_RIGOR.md §4). Les deux diagnostics réutilisent
# `cross_val_values` (même schéma anti-fuite : un point n'est jamais noté par un
# modèle entraîné sur son propre match) — aucun nouveau risque de fuite.


def _oos_predictions_and_outcomes(
    model: ActionValueModel, events: pd.DataFrame, n_folds: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Prédictions OOS (via `cross_val_values`) et issues réalisées, filtrées des NaN.

    Réutilise les hyperparamètres de `model` (colonnes, vocabulaire, shrinkage)
    pour re-entraîner par pli, exactement comme `cross_val_values` : le modèle
    passé en argument sert de gabarit de configuration, pas de prédicteur direct
    (qui serait en-échantillon et donc circulaire).
    """
    oos = cross_val_values(
        events, model.context_cols, model.action_col, tuple(model.actions),
        model.target, model.alpha, model.beta, n_folds=n_folds, seed=seed,
    )
    y = pd.to_numeric(events[model.target], errors="coerce").to_numpy()
    valid = ~np.isnan(oos) & ~np.isnan(y)
    return oos[valid], y[valid]


def brier_score(
    model: ActionValueModel, events: pd.DataFrame, n_folds: int = 5, seed: int = 42
) -> float:
    """Score de Brier de `model` sur `events`, évalué hors-échantillon (anti-fuite).

    Brier = moyenne((probabilité prédite − issue réalisée)²) ; 0 = parfait,
    0.25 = aussi bon qu'une prédiction constante à 0.5 sur une cible équilibrée.

    Args:
        model: `ActionValueModel` dont on réutilise les hyperparamètres (colonnes
            de contexte, action, vocabulaire, shrinkage) — pas les poids fittés
            directement, pour rester hors-échantillon (cf. `cross_val_values`).
        events: décisions (contexte + action + issue, avec `match_id`).
        n_folds: nombre de plis (par match).
        seed: graine d'affectation des plis.

    Returns:
        Score de Brier (>= 0) ; `nan` si `events` ne fournit aucune paire valide.
    """
    oos, y = _oos_predictions_and_outcomes(model, events, n_folds, seed)
    if len(oos) == 0:
        return float("nan")
    return float(np.mean((oos - y) ** 2))


def reliability_table(
    model: ActionValueModel,
    events: pd.DataFrame,
    n_bins: int = 10,
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Diagramme de fiabilité de `model` : prédiction moyenne vs taux observé par tranche.

    Regroupe les prédictions OOS en `n_bins` tranches de probabilité (quantiles),
    et compare dans chaque tranche la prédiction moyenne à la fréquence réelle de
    victoire du frappeur. Un modèle bien calibré a `mean_predicted ≈ mean_actual`
    dans toutes les tranches.

    Args:
        model: `ActionValueModel` dont on réutilise les hyperparamètres (cf.
            `brier_score`).
        events: décisions (contexte + action + issue, avec `match_id`).
        n_bins: nombre de tranches de probabilité visées (repli automatique si
            les prédictions comportent trop de valeurs égales pour `n_bins`
            tranches distinctes).
        n_folds: nombre de plis (par match).
        seed: graine d'affectation des plis.

    Returns:
        DataFrame indexé par tranche (0 = probabilités les plus basses) avec
        `mean_predicted`, `mean_actual`, `gap` (= predicted − actual) et `n`.
        Vide si `events` ne fournit aucune paire valide.
    """
    oos, y = _oos_predictions_and_outcomes(model, events, n_folds, seed)
    if len(oos) == 0:
        return pd.DataFrame(columns=["mean_predicted", "mean_actual", "gap", "n"])

    n_unique = len(np.unique(oos))
    bins = pd.qcut(oos, q=min(n_bins, n_unique), labels=False, duplicates="drop")
    df = pd.DataFrame({"predicted": oos, "actual": y, "bin": bins})
    table = df.groupby("bin").agg(
        mean_predicted=("predicted", "mean"),
        mean_actual=("actual", "mean"),
        n=("actual", "size"),
    )
    table["gap"] = table["mean_predicted"] - table["mean_actual"]
    return table[["mean_predicted", "mean_actual", "gap", "n"]]


# --------------------------------------------------------------------------
# J37 — Calibration empirique d'alpha/beta (grille × validation croisée)
# --------------------------------------------------------------------------
#
# `alpha=20, beta=50` étaient fixés à la main (MATH_RIGOR.md §1). Option B
# (pragmatique, retenue) : grid-search par validation croisée, en minimisant
# le score de Brier hors-échantillon (J33) — la CALIBRATION, pas la seule
# corrélation, car c'est elle qui légitime la lecture d'un edge en points de
# probabilité (Efron & Morris 1975 justifient l'existence d'un optimum
# dérivable des données ; on l'approche ici par recherche plutôt que par
# formule fermée, pour rester dans le pipeline anti-fuite existant sans
# nouveau solveur).

# Grilles de recherche par défaut (encadrent la valeur historique 20/50).
DEFAULT_ALPHA_GRID = (5.0, 10.0, 20.0, 40.0, 80.0)
DEFAULT_BETA_GRID = (10.0, 25.0, 50.0, 100.0, 200.0)


def calibrate_alpha_beta(
    events: pd.DataFrame,
    context_cols: list[str],
    action_col: str,
    actions: tuple[str, ...],
    target: str = TARGET,
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
    beta_grid: tuple[float, ...] = DEFAULT_BETA_GRID,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[float, float, pd.DataFrame]:
    """Sélectionne `(alpha, beta)` par grille × validation croisée (J37).

    Balaie `alpha_grid × beta_grid`, évalue chaque combinaison par
    `brier_score` (hors-échantillon, même schéma anti-fuite que
    `cross_val_values` — aucun nouveau risque de fuite), et retient la paire
    de Brier minimal. Les modèles de la grille ne sont PAS `.fit()` avant
    l'appel : `brier_score` ne lit que leurs hyperparamètres et refit par pli
    en interne (cf. `_oos_predictions_and_outcomes`).

    Args:
        events: décisions (contexte + action + issue, avec `match_id`).
        context_cols, action_col, actions, target: définition du modèle.
        alpha_grid, beta_grid: valeurs candidates.
        n_folds, seed: paramètres de la validation croisée.

    Returns:
        `(best_alpha, best_beta, grid)` — `grid` est le DataFrame
        `alpha, beta, brier` complet, pour audit/traçabilité du choix (ne pas
        se contenter du résultat : documenter pourquoi).
    """
    rows = []
    for alpha in alpha_grid:
        for beta in beta_grid:
            model = ActionValueModel(context_cols, action_col, actions, target, alpha, beta)
            rows.append({"alpha": alpha, "beta": beta, "brier": brier_score(model, events, n_folds, seed)})
    grid = pd.DataFrame(rows)
    valid = grid.dropna(subset=["brier"])
    if len(valid) == 0:
        return float(alpha_grid[0]), float(beta_grid[0]), grid
    best = valid.loc[valid["brier"].idxmin()]
    return float(best["alpha"]), float(best["beta"]), grid
