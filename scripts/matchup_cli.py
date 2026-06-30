"""CLI interactif de matchup pré-match (feature BONUS).

Programme terminal autonome : on le lance une fois, on choisit deux joueurs
(X préparé, Y adversaire), et il génère le rapport pré-match 3 blocs (+ figures).

Cette feature est un BONUS : elle ne fait qu'IMPORTER et réutiliser l'API
existante (loader, player_model, engine, report, viz). Elle ne modifie aucun
fichier du projet et ne change aucun comportement existant.

Usage :
    python scripts/matchup_cli.py [--sample N | --full] [--min-serves N]
                                  [--top-n N] [--no-save] [--no-figures]

Déroulé : construction (une fois) au démarrage -> menu -> sélection X/Y ->
rapport affiché + sauvegardé sous matchup/<X>_vs_<Y>/ -> boucle.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")  # terminal sans affichage : on sauvegarde des PNG
import matplotlib.pyplot as plt  # noqa: E402

# Racine du projet dans le path (le script vit dans scripts/).
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from src.data import loader  # noqa: E402
from src.matchup import engine, report  # noqa: E402
from src.models import player_model as pm  # noqa: E402
from src.viz import charts, heatmaps  # noqa: E402

OUT_DIR = os.path.join(_ROOT, "matchup")


def _slug(name: str) -> str:
    """Nom de joueur -> nom de dossier sûr."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rapport de matchup pré-match interactif.")
    p.add_argument("--sample", type=int, default=2500,
                   help="nombre de matchs de l'échantillon (défaut 2500).")
    p.add_argument("--full", action="store_true",
                   help="utiliser tout le jeu de données (ignore --sample, lent).")
    p.add_argument("--min-serves", type=int, default=600,
                   help="volume minimal de services pour lister un joueur (défaut 600).")
    p.add_argument("--top-n", type=int, default=3,
                   help="nombre de situations par bloc du rapport (défaut 3).")
    p.add_argument("--no-save", action="store_true", help="ne rien écrire sur disque.")
    p.add_argument("--no-figures", action="store_true",
                   help="sauver report.md mais pas les figures PNG.")
    return p.parse_args(argv)


def build_environment(args: argparse.Namespace):
    """Charge les données et construit les références de population (une fois).

    Returns:
        Tuple (references, points, matches, players) où `players` est une liste
        de couples (nom, volume) triés par volume décroissant.
    """
    print("Chargement des données MCP...")
    matches = loader.load_matches("m")
    points = loader.load_points("m")

    if args.full:
        sample = points
        print(f"Jeu complet : {len(points)} points.")
    else:
        rng = np.random.RandomState(0)  # set de joueurs déterministe
        ids = points["match_id"].dropna().unique()
        sample_ids = set(rng.choice(ids, size=min(args.sample, len(ids)), replace=False))
        sample = points[points["match_id"].isin(sample_ids)].copy()
        print(f"Échantillon : {len(sample_ids)} matchs, {len(sample)} points.")

    print("Construction des références de population (peut prendre 1-3 min)...")
    refs = pm.build_references(sample, matches)

    vol = refs.serve_decisions["hitter"].value_counts()
    players = [(name, int(n)) for name, n in vol.items() if n >= args.min_serves]
    return refs, sample, matches, players


def make_model_getter(refs, points, matches):
    """Retourne une fonction qui construit/mémorise le PlayerModel d'un joueur."""
    cache: dict = {}

    def get_model(name: str):
        if name not in cache:
            print(f"  (construction du modèle de {name}...)")
            cache[name] = pm.build_player_model(name, refs, points, matches, min_samples=20)
        return cache[name]

    return get_model


def print_menu(players) -> None:
    print("\nJoueurs disponibles :")
    for i, (name, n) in enumerate(players, 1):
        print(f"  {i:2d}. {name}  ({n} services)")


def select_player(prompt: str, players, exclude: str | None = None):
    """Demande un joueur par son numéro. Retourne le nom, ou None pour quitter."""
    while True:
        raw = input(f"{prompt} (numéro, ou 'q' pour quitter) : ").strip()
        if raw.lower() in ("q", "quit", "exit"):
            return None
        if not raw.isdigit():
            print("  Entrée invalide : tapez un numéro de la liste.")
            continue
        idx = int(raw)
        if not 1 <= idx <= len(players):
            print(f"  Numéro hors plage (1-{len(players)}).")
            continue
        name = players[idx - 1][0]
        if exclude is not None and name == exclude:
            print("  X et Y doivent être différents.")
            continue
        return name


def save_outputs(matchup, model_x, model_y, txt: str, with_figures: bool) -> str:
    """Écrit report.md (+ figures) dans matchup/<X>_vs_<Y>/. Retourne le dossier."""
    folder = os.path.join(OUT_DIR, f"{_slug(model_x.player)}_vs_{_slug(model_y.player)}")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "report.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    if with_figures:
        figs = {
            "heatmap.png": heatmaps.serve_direction_heatmap(model_y),
            "return_strength.png": charts.return_strength_chart(model_y),
            "pressure.png": charts.pressure_chart(model_x),
            "impact.png": charts.matchup_impact_chart(matchup, top_n=4),
            # J24 — visuels enrichis : palette/phase de l'adversaire + impact d'échange.
            "palette.png": charts.palette_chart(model_y),
            "rally_impact.png": charts.rally_impact_chart(matchup, top_n=4),
        }
        for fname, fig in figs.items():
            fig.savefig(os.path.join(folder, fname), dpi=90)
            plt.close(fig)
    return folder


def run_matchup(x_name, y_name, get_model, args) -> None:
    mx, my = get_model(x_name), get_model(y_name)
    matchup = engine.build_matchup(mx, my, min_serve=20, min_return=20, min_freq=0.15)
    txt = report.render_report(matchup, my, top_n=args.top_n)

    print("\n" + "=" * 78)
    print(txt)
    print("=" * 78)

    if not args.no_save:
        folder = save_outputs(matchup, mx, my, txt, with_figures=not args.no_figures)
        what = "report.md" + ("" if args.no_figures else " + figures")
        print(f"\n[sauvegardé] {what} dans {folder}")


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # accents sûrs (best-effort)
    except Exception:
        pass

    refs, points, matches, players = build_environment(args)
    if len(players) < 2:
        print(f"Pas assez de joueurs au-dessus du seuil (--min-serves {args.min_serves}).")
        return 1

    get_model = make_model_getter(refs, points, matches)
    print(f"\nPrêt. {len(players)} joueurs disponibles.")

    try:
        while True:
            print_menu(players)
            x_name = select_player("Joueur préparé X", players)
            if x_name is None:
                break
            y_name = select_player("Adversaire Y", players, exclude=x_name)
            if y_name is None:
                break

            run_matchup(x_name, y_name, get_model, args)

            again = input("\nAutre matchup ? (o/n) : ").strip().lower()
            if again not in ("o", "oui", "y", "yes"):
                break
    except (KeyboardInterrupt, EOFError):
        print()

    print("Au revoir.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
