"""Tests des visualisations (`src/viz/heatmaps.py`, `charts.py`, J14).

Vérifie que chaque fonction produit une `Figure` matplotlib sans erreur, en mode
headless (backend Agg). Réutilise les `PlayerModel` synthétiques de `test_engine`.
"""

import matplotlib

matplotlib.use("Agg")  # headless avant tout import pyplot
import matplotlib.pyplot as plt  # noqa: E402

from src.matchup.engine import build_matchup  # noqa: E402
from src.viz import charts, heatmaps  # noqa: E402
from tests.test_engine import _x_and_y  # noqa: E402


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
