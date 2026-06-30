"""Tests des visualisations (`src/viz/heatmaps.py`, `charts.py`, J14).

Vérifie que chaque fonction produit une `Figure` matplotlib sans erreur, en mode
headless (backend Agg). Réutilise les `PlayerModel` synthétiques de `test_engine`.
"""

import matplotlib

matplotlib.use("Agg")  # headless avant tout import pyplot
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.matchup.engine import build_matchup  # noqa: E402
from src.viz import charts, heatmaps  # noqa: E402
from tests.test_engine import _add_rally, _x_and_y  # noqa: E402


def test_serve_direction_heatmap():
    x, _ = _x_and_y()
    fig = heatmaps.serve_direction_heatmap(x)
    assert isinstance(fig, plt.Figure)
    assert len(fig.axes) >= 1
    plt.close(fig)


def test_return_strength_chart():
    x, _ = _x_and_y()
    fig = charts.return_strength_chart(x)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_pressure_chart():
    x, _ = _x_and_y()
    fig = charts.pressure_chart(x)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_matchup_impact_chart():
    x, y = _x_and_y()
    mu = build_matchup(x, y, min_serve=20, min_return=20, min_freq=0.15)
    fig = charts.matchup_impact_chart(mu, top_n=3)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_win_probability():
    fig = charts.plot_win_probability([0.64, 0.7, 0.55, 1.0])
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


# --- J24 : visualisations enrichies ----------------------------------------

def test_palette_chart():
    x, _ = _x_and_y()
    x.palette = pd.DataFrame(
        [
            {"game_phase": "filet", "skill_type": "volee", "n": 10, "n_group": 12, "freq": 0.83},
            {"game_phase": "filet", "skill_type": "smash", "n": 2, "n_group": 12, "freq": 0.17},
            {"game_phase": "neutre", "skill_type": "cd_fond", "n": 50, "n_group": 100, "freq": 0.5},
            {"game_phase": "neutre", "skill_type": "revers_fond", "n": 50, "n_group": 100, "freq": 0.5},
        ]
    )
    fig = charts.palette_chart(x)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_rally_impact_chart():
    x, y = _x_and_y()
    yprof = [
        {"off_def_band": "neutre", "direction": "fh_side", "n": 60, "n_group": 100, "freq": 0.6},
        {"off_def_band": "neutre", "direction": "bh_side", "n": 40, "n_group": 100, "freq": 0.4},
    ]
    _add_rally(y, yprof, [], [])
    xdef = [
        {"off_def_band": "neutre", "direction": "fh_side", "n": 120, "win_rate": 0.58},
        {"off_def_band": "neutre", "direction": "bh_side", "n": 120, "win_rate": 0.45},
    ]
    xpop = [
        {"off_def_band": "neutre", "direction": "fh_side", "n": 1000, "win_rate": 0.50},
        {"off_def_band": "neutre", "direction": "bh_side", "n": 1000, "win_rate": 0.50},
    ]
    _add_rally(x, [], xdef, xpop)
    mu = build_matchup(x, y, min_rally=10, min_freq=0.15, floor=30)
    fig = charts.rally_impact_chart(mu, top_n=3)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)
