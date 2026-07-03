"""Tests du modèle de valeur d'action V(a|s) (`src/models/action_value.py`).

Couvre l'attribution de l'issue au frappeur, le shrinkage empirique, les replis
(action/contexte inconnus), et surtout l'ANTI-FUITE de l'estimation croisée.
"""

import numpy as np
import pandas as pd
import pytest

from src.models import action_value as av
from src.models import player_policy as pp


# --- attach_outcome --------------------------------------------------------

def test_attach_outcome_striker_perspective():
    shots = pd.DataFrame(
        {
            "match_id": ["m", "m"],
            "Pt": [1, 1],
            "shot_index": [0, 1],
            "role": ["server", "returner"],
            "hitter": ["A", "B"],
            "direction": ["t", "fh_side"],
        }
    )
    points = pd.DataFrame({"match_id": ["m"], "Pt": [1], "Svr": [1], "PtWinner": [1]})
    out = av.attach_outcome(shots, points)
    # Le serveur (P1) gagne -> serveur striker_won=1, retourneur striker_won=0.
    assert out.loc[out["role"] == "server", "striker_won"].iloc[0] == 1.0
    assert out.loc[out["role"] == "returner", "striker_won"].iloc[0] == 0.0


# --- ActionValueModel : shrinkage et valeurs ------------------------------

def _serve_events(n_wide_win, n_wide_loss, n_t_win, n_t_loss):
    rows = []
    rows += [{"match_id": "m", "serve_side": "d", "serve_num": "1st", "direction": "wide", "striker_won": 1.0}] * n_wide_win
    rows += [{"match_id": "m", "serve_side": "d", "serve_num": "1st", "direction": "wide", "striker_won": 0.0}] * n_wide_loss
    rows += [{"match_id": "m", "serve_side": "d", "serve_num": "1st", "direction": "t", "striker_won": 1.0}] * n_t_win
    rows += [{"match_id": "m", "serve_side": "d", "serve_num": "1st", "direction": "t", "striker_won": 0.0}] * n_t_loss
    return pd.DataFrame(rows)


def test_value_orders_actions_and_is_bounded():
    ev = _serve_events(80, 20, 20, 80)   # wide gagne 80%, t gagne 20%
    m = av.fit_action_value(ev, ["serve_side", "serve_num"], "direction", pp.SERVE_DIR_VOCAB, alpha=1.0, beta=1.0)
    v_wide = m.value(("d", "1st"), "wide")
    v_t = m.value(("d", "1st"), "t")
    assert v_wide > v_t
    for a in pp.SERVE_DIR_VOCAB:
        assert 0.0 <= m.value(("d", "1st"), a) <= 1.0


def test_unknown_action_falls_back_to_context_mean():
    ev = _serve_events(50, 50, 30, 70)
    m = av.fit_action_value(ev, ["serve_side", "serve_num"], "direction", pp.SERVE_DIR_VOCAB)
    # "body" jamais observé dans ce contexte -> moyenne du contexte.
    assert m.value(("d", "1st"), "body") == pytest.approx(m.context_mean_[("d", "1st")])


def test_unknown_context_falls_back_to_global():
    ev = _serve_events(50, 50, 50, 50)
    m = av.fit_action_value(ev, ["serve_side", "serve_num"], "direction", pp.SERVE_DIR_VOCAB)
    assert m.value(("zzz", "9th"), "wide") == pytest.approx(m.global_)


def test_shrinkage_pulls_sparse_cell_toward_context():
    # Cellule "t" à 1 seul échantillon gagnant : la valeur ne doit pas valoir 1.0
    # (tirée vers la moyenne du contexte par le shrinkage).
    ev = _serve_events(200, 200, 1, 0)
    m = av.fit_action_value(ev, ["serve_side", "serve_num"], "direction", pp.SERVE_DIR_VOCAB, alpha=20.0)
    v_t = m.value(("d", "1st"), "t")
    assert v_t < 0.95
    assert abs(v_t - m.context_mean_[("d", "1st")]) < 0.1


# --- fit_cells : shrinkage depuis des cellules pré-agrégées (J39) ----------

def test_fit_cells_matches_fit_on_expanded_events():
    # `fit_cells` (cellules n/win_rate) doit reproduire EXACTEMENT `fit` sur les
    # décisions dépliées : même moyenne globale, mêmes moyennes de contexte,
    # mêmes valeurs de cellule (le moteur matchup n'a que des ratios agrégés, J39).
    ev = _serve_events(80, 20, 30, 70)                 # wide 80/100, t 30/100
    ctx, action = ["serve_side", "serve_num"], "direction"
    m_ev = av.fit_action_value(ev, ctx, action, pp.SERVE_DIR_VOCAB, alpha=20.0, beta=50.0)

    cells = ev.groupby(ctx + [action])["striker_won"].agg(n="size", win_rate="mean").reset_index()
    m_cells = av.ActionValueModel(ctx, action, pp.SERVE_DIR_VOCAB, alpha=20.0, beta=50.0).fit_cells(cells)

    assert m_cells.global_ == pytest.approx(m_ev.global_)
    assert m_cells.context_mean_[("d", "1st")] == pytest.approx(m_ev.context_mean_[("d", "1st")])
    for a in ("wide", "t"):
        assert m_cells.value(("d", "1st"), a) == pytest.approx(m_ev.value(("d", "1st"), a))


def test_fit_cells_empty_is_global_half():
    m = av.ActionValueModel(["ctx"], "direction", ("wide", "t")).fit_cells(
        pd.DataFrame(columns=["ctx", "direction", "n", "win_rate"])
    )
    assert m.global_ == pytest.approx(0.5)
    assert m.value(("z",), "wide") == pytest.approx(0.5)


# --- cross_val_values : ANTI-FUITE -----------------------------------------

def test_cross_val_is_leakage_free():
    # Un match "A" où le frappeur gagne TOUS ses points (y=1) ; la population
    # joue la même action à ~50%. La valeur OOS des points de A doit refléter la
    # population (~0.5), PAS leur propre issue (1.0).
    rows = []
    rows += [{"match_id": "A", "ctx": "d", "direction": "wide", "striker_won": 1.0}] * 12
    for j in range(12):
        rows += [{"match_id": f"B{j}", "ctx": "d", "direction": "wide", "striker_won": 1.0}] * 5
        rows += [{"match_id": f"B{j}", "ctx": "d", "direction": "wide", "striker_won": 0.0}] * 5
    ev = pd.DataFrame(rows)

    oos = av.cross_val_values(ev, ["ctx"], "direction", ("wide", "body", "t"), alpha=5.0, beta=5.0, n_folds=5)
    assert not np.isnan(oos).any()
    assert np.nanmin(oos) >= 0.0 and np.nanmax(oos) <= 1.0
    # Les points du match A ne récupèrent pas leur issue (1.0) mais ~population.
    a_mask = (ev["match_id"] == "A").to_numpy()
    assert oos[a_mask].mean() < 0.65


def test_cross_val_empty():
    ev = pd.DataFrame(columns=["match_id", "ctx", "direction", "striker_won"])
    out = av.cross_val_values(ev, ["ctx"], "direction", ("wide",))
    assert len(out) == 0


# --- extraction des décisions de valeur ------------------------------------

def _toy_shots_out():
    return pd.DataFrame(
        {
            "match_id": ["m"] * 3,
            "Pt": [1, 1, 1],
            "shot_index": [0, 1, 2],
            "role": ["server", "returner", "server"],
            "hitter": ["A", "B", "A"],
            "shot_type": ["serve", "forehand", "backhand"],
            "direction": ["wide", "fh_side", "bh_side"],
            "position": [None, None, None],
            "off_def_band": ["neutre", "neutre", "neutre"],
            "serve_side": ["deuce", "deuce", "deuce"],
            "serve_num": ["1st", "1st", "1st"],
            "striker_won": [1.0, 0.0, 1.0],
        }
    )


def test_serve_and_rally_value_events_filtering():
    shots = _toy_shots_out()
    serve = av.serve_value_events(shots)
    rally = av.rally_value_events(shots)
    assert list(serve["direction"]) == ["wide"]              # uniquement le service
    assert list(rally["shot_type"]) == ["backhand"]          # uniquement l'échange (index>=2)
    assert "striker_won" in serve.columns and "striker_won" in rally.columns
    # J19 : contexte enrichi présent ; importance "low" sans points.
    for col in av.RALLY_CONTEXT:
        assert col in rally.columns
    assert set(rally["importance"]) <= {"low"}


def test_rally_value_events_importance_from_points():
    shots = _toy_shots_out()
    # Point en break point (retourneur à 40-30 du point de vue serveur) -> high.
    points = pd.DataFrame(
        {"match_id": ["m"], "Pt": [1], "Svr": [1], "PtWinner": [1],
         "Set1": [0], "Set2": [0], "Gm1": [0], "Gm2": [0],
         "Pts": ["30-40"], "TbSet": [0]}
    )
    rally = av.rally_value_events(shots, points)
    assert set(rally["importance"]) <= {"low", "high"}
    assert rally["importance"].iloc[0] == "high"


def test_enriched_rally_value_oos_calibrated_and_leakage_free():
    # Issue INDÉPENDANTE du contexte enrichi et de l'action -> V_oos doit être
    # calibrée (moyenne ~ taux de base) et NON corrélée à l'issue (pas de fuite).
    rng = np.random.RandomState(0)
    bands = ["neutre", "repousse", "dans_le_court"]
    phases = ["neutre", "construction", "defense"]
    rows = []
    for m in range(40):
        for _ in range(30):
            rows.append(
                {
                    "match_id": f"m{m}",
                    "shot_type": rng.choice(["forehand", "backhand"]),
                    "off_def_band": rng.choice(bands),
                    "game_phase": rng.choice(phases),
                    "importance": rng.choice(["low", "high"]),
                    "direction": rng.choice(pp.RALLY_DIR_VOCAB),
                    "striker_won": float(rng.rand() < 0.5),
                }
            )
    ev = pd.DataFrame(rows)
    oos = av.cross_val_values(
        ev, av.RALLY_CONTEXT, "direction", pp.RALLY_DIR_VOCAB,
        alpha=20.0, beta=50.0, n_folds=5,
    )
    assert not np.isnan(oos).any()
    assert np.nanmin(oos) >= 0.0 and np.nanmax(oos) <= 1.0
    y = ev["striker_won"].to_numpy()
    assert abs(np.nanmean(oos) - y.mean()) < 0.03          # calibration
    assert abs(np.corrcoef(oos, y)[0, 1]) < 0.1            # pas de fuite


# --- brier_score / reliability_table : diagnostics de calibration (J33) ----

def _calibrated_context_events(n_matches=40, per_match=30, seed=0):
    # Issue déterminée par le contexte (a=0.2, b=0.5, c=0.8) : un modèle bien
    # spécifié doit retrouver ces taux, donc être bien calibré (Brier < 0.25).
    rng = np.random.RandomState(seed)
    probs = {"a": 0.2, "b": 0.5, "c": 0.8}
    rows = []
    for m in range(n_matches):
        for _ in range(per_match):
            ctx = rng.choice(list(probs))
            rows.append(
                {
                    "match_id": f"m{m}",
                    "ctx": ctx,
                    "direction": rng.choice(pp.RALLY_DIR_VOCAB),
                    "striker_won": float(rng.rand() < probs[ctx]),
                }
            )
    return pd.DataFrame(rows)


def test_brier_score_beats_constant_baseline_when_context_informative():
    ev = _calibrated_context_events()
    model = av.fit_action_value(ev, ["ctx"], "direction", pp.RALLY_DIR_VOCAB, alpha=5.0, beta=5.0)
    b = av.brier_score(model, ev)
    # Brier d'une prédiction constante à la moyenne globale (~0.5) = 0.25 ;
    # un contexte informatif doit faire mieux.
    assert 0.0 <= b < 0.25


def test_brier_score_near_baseline_when_uninformative():
    rng = np.random.RandomState(1)
    rows = [
        {"match_id": f"m{m}", "ctx": rng.choice(["a", "b", "c"]),
         "direction": rng.choice(pp.RALLY_DIR_VOCAB), "striker_won": float(rng.rand() < 0.5)}
        for m in range(40) for _ in range(30)
    ]
    ev = pd.DataFrame(rows)
    model = av.fit_action_value(ev, ["ctx"], "direction", pp.RALLY_DIR_VOCAB, alpha=5.0, beta=5.0)
    b = av.brier_score(model, ev)
    assert abs(b - 0.25) < 0.02


def test_brier_score_empty_events_is_nan():
    ev = pd.DataFrame(columns=["match_id", "ctx", "direction", "striker_won"])
    model = av.fit_action_value(ev, ["ctx"], "direction", pp.RALLY_DIR_VOCAB)
    assert np.isnan(av.brier_score(model, ev))


def test_brier_score_is_leakage_free():
    # Même scenario que test_cross_val_is_leakage_free : un match où le frappeur
    # gagne systématiquement (y=1) ne doit pas artificiellement faire baisser le
    # Brier via une prédiction ~1.0 apprise sur ses propres points.
    rows = []
    rows += [{"match_id": "A", "ctx": "d", "direction": "wide", "striker_won": 1.0}] * 12
    for j in range(12):
        rows += [{"match_id": f"B{j}", "ctx": "d", "direction": "wide", "striker_won": 1.0}] * 5
        rows += [{"match_id": f"B{j}", "ctx": "d", "direction": "wide", "striker_won": 0.0}] * 5
    ev = pd.DataFrame(rows)
    model = av.fit_action_value(ev, ["ctx"], "direction", ("wide", "body", "t"), alpha=5.0, beta=5.0)
    b = av.brier_score(model, ev, n_folds=5)
    # Si le match A fuitait, sa prédiction OOS vaudrait ~1.0 (Brier quasi nul sur A).
    # Hors-échantillon, elle doit rester proche de la population (~0.5) -> Brier notable.
    assert b > 0.15


def test_reliability_table_columns_and_bin_count():
    ev = _calibrated_context_events()
    model = av.fit_action_value(ev, ["ctx"], "direction", pp.RALLY_DIR_VOCAB, alpha=5.0, beta=5.0)
    table = av.reliability_table(model, ev, n_bins=10)
    assert list(table.columns) == ["mean_predicted", "mean_actual", "gap", "n"]
    assert table["n"].sum() == len(ev)
    assert len(table) <= 10


def test_reliability_table_well_calibrated_small_gaps():
    ev = _calibrated_context_events()
    model = av.fit_action_value(ev, ["ctx"], "direction", pp.RALLY_DIR_VOCAB, alpha=5.0, beta=5.0)
    table = av.reliability_table(model, ev, n_bins=5)
    assert table["gap"].abs().max() < 0.1


def test_reliability_table_empty_events():
    ev = pd.DataFrame(columns=["match_id", "ctx", "direction", "striker_won"])
    model = av.fit_action_value(ev, ["ctx"], "direction", pp.RALLY_DIR_VOCAB)
    table = av.reliability_table(model, ev)
    assert len(table) == 0
    assert list(table.columns) == ["mean_predicted", "mean_actual", "gap", "n"]


# --- calibrate_alpha_beta : grid-search par validation croisée (J37) --------

def test_calibrate_alpha_beta_grid_shape_and_self_consistency():
    ev = _calibrated_context_events()
    alpha_grid, beta_grid = (5.0, 20.0, 80.0), (10.0, 50.0)
    best_alpha, best_beta, grid = av.calibrate_alpha_beta(
        ev, ["ctx"], "direction", pp.RALLY_DIR_VOCAB,
        alpha_grid=alpha_grid, beta_grid=beta_grid, n_folds=3,
    )
    assert len(grid) == len(alpha_grid) * len(beta_grid)
    assert set(grid.columns) == {"alpha", "beta", "brier"}
    assert best_alpha in alpha_grid and best_beta in beta_grid
    # Auto-cohérence : (best_alpha, best_beta) doit être l'argmin exact de la grille.
    row = grid[(grid["alpha"] == best_alpha) & (grid["beta"] == best_beta)].iloc[0]
    assert row["brier"] == pytest.approx(grid["brier"].min())


def test_calibrate_alpha_beta_strong_shrinkage_helps_when_action_is_pure_noise():
    # Beaucoup de contextes, très peu de points par cellule (contexte x action),
    # et l'action n'a AUCUN effet réel sur l'issue (bruit pur) -> un alpha faible
    # sur-apprend le bruit de petites cellules, un alpha fort (proche de la
    # moyenne du contexte, elle-même bien estimée) doit avoir un meilleur Brier.
    rng = np.random.RandomState(0)
    contexts = [f"c{i}" for i in range(15)]
    ctx_prob = {c: rng.uniform(0.2, 0.8) for c in contexts}
    rows = []
    for m in range(60):
        for _ in range(20):
            ctx = rng.choice(contexts)
            rows.append(
                {
                    "match_id": f"m{m}",
                    "ctx": ctx,
                    "direction": rng.choice(pp.RALLY_DIR_VOCAB),  # sans effet sur y
                    "striker_won": float(rng.rand() < ctx_prob[ctx]),
                }
            )
    ev = pd.DataFrame(rows)
    best_alpha, _, grid = av.calibrate_alpha_beta(
        ev, ["ctx"], "direction", pp.RALLY_DIR_VOCAB,
        alpha_grid=(1.0, 200.0), beta_grid=(50.0,), n_folds=5,
    )
    # Le Brier au fort shrinkage doit être strictement meilleur (plus bas) que
    # celui du shrinkage quasi nul.
    weak = grid.loc[grid["alpha"] == 1.0, "brier"].iloc[0]
    strong = grid.loc[grid["alpha"] == 200.0, "brier"].iloc[0]
    assert strong < weak
    assert best_alpha == 200.0


def test_calibrate_alpha_beta_empty_events_falls_back_to_first_grid_value():
    ev = pd.DataFrame(columns=["match_id", "ctx", "direction", "striker_won"])
    best_alpha, best_beta, grid = av.calibrate_alpha_beta(
        ev, ["ctx"], "direction", pp.RALLY_DIR_VOCAB,
        alpha_grid=(5.0, 20.0), beta_grid=(10.0, 50.0),
    )
    assert best_alpha == 5.0 and best_beta == 10.0
    assert grid["brier"].isna().all()
