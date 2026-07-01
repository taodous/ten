"""Génération en lot des rapports pré-match (matchup/<X>_vs_<Y>/report.md).

Reproduit le lot des 90 matchups (paires ordonnées des joueurs à fort volume)
à partir du pipeline Phase 2 : `PlayerModel` (J11) -> moteur matchup (J12) ->
rapport 3 blocs (J13). Écrit aussi `_summary.csv` (agrégats par matchup) et
`_player_stats.csv` (agrégats par joueur).

Paramètres alignés sur le lot d'origine : échantillon déterministe de 2500 matchs
(RandomState(0)), joueurs avec >= 600 services, top-3 situations par bloc.

Usage :
    python scripts/generate_matchups.py [--sample N | --full] [--min-serves N]
                                        [--top-n N]
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.data import loader  # noqa: E402
from src.matchup import engine, report  # noqa: E402
from src.models import player_model as pm  # noqa: E402

OUT_DIR = os.path.join(_ROOT, "matchup")


def _slug(name: str) -> str:
    """Nom de joueur -> nom de dossier sûr."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Génération en lot des rapports de matchup.")
    p.add_argument("--sample", type=int, default=2500, help="nombre de matchs (défaut 2500).")
    p.add_argument("--full", action="store_true", help="tout le jeu de données (lent).")
    p.add_argument("--min-serves", type=int, default=150,
                   help="volume minimal de services pour construire un modèle (défaut 150).")
    p.add_argument("--players", type=str, default=None,
                   help="liste explicite de joueurs (noms canoniques séparés par des virgules).")
    p.add_argument("--all-players", action="store_true",
                   help="traiter TOUS les joueurs au-dessus du seuil (au lieu des dossiers existants).")
    p.add_argument("--top-n", type=int, default=3, help="situations par bloc (défaut 3).")
    return p.parse_args(argv)


def build_environment(args: argparse.Namespace):
    """Charge les données, échantillonne et construit les références de population."""
    print("Chargement des données MCP...")
    matches = loader.load_matches("m")
    points = loader.load_points("m")

    if args.full:
        sample = points
        print(f"Jeu complet : {len(points)} points.")
    else:
        rng = np.random.RandomState(0)  # échantillon déterministe
        ids = points["match_id"].dropna().unique()
        sample_ids = set(rng.choice(ids, size=min(args.sample, len(ids)), replace=False))
        sample = points[points["match_id"].isin(sample_ids)].copy()
        print(f"Échantillon : {len(sample_ids)} matchs, {len(sample)} points.")

    print("Construction des références de population (1-3 min)...")
    refs = pm.build_references(sample, matches)
    vol = refs.serve_decisions["hitter"].value_counts()

    target = _target_players(args)
    if target:
        # Liste curée (ex. joueurs déjà présents dans matchup/) : on garde ceux qui
        # ont assez de données dans l'échantillon pour un modèle exploitable.
        players = [p for p in target if int(vol.get(p, 0)) >= args.min_serves]
        missing = [p for p in target if p not in players]
        if missing:
            print(f"  (ignorés, volume insuffisant dans l'échantillon : {', '.join(missing)})")
    else:
        players = [name for name, n in vol.items() if n >= args.min_serves]
    return refs, sample, matches, players


def _existing_matchup_players() -> list[str]:
    """Joueurs déjà présents dans matchup/ (dé-sluggés depuis les dossiers X_vs_Y)."""
    names: set[str] = set()
    if not os.path.isdir(OUT_DIR):
        return []
    for entry in os.listdir(OUT_DIR):
        path = os.path.join(OUT_DIR, entry)
        if os.path.isdir(path) and "_vs_" in entry:
            for side in entry.split("_vs_"):
                names.add(side.replace("_", " "))
    return sorted(names)


def _target_players(args: argparse.Namespace) -> list[str]:
    """Ensemble de joueurs à traiter : `--players` explicite, sinon dossiers existants."""
    if getattr(args, "players", None):
        return [p.strip() for p in args.players.split(",") if p.strip()]
    if not getattr(args, "all_players", False):
        return _existing_matchup_players()
    return []


def player_stats_row(model: pm.PlayerModel) -> dict:
    """Agrégats par joueur pour `_player_stats.csv`."""
    ent = model.serve_predictability["entropy"]
    return {
        "n_serves": model.n_serves,
        "n_returns": model.n_returns,
        "serve_entropy": float(ent.mean()) if len(ent) else np.nan,
        "return_baseline": engine._returner_baseline(model),
        "pressure_sq_drop": engine._pressure_fragility(model).get("sq_drop", np.nan),
    }


def summary_row(mu: engine.Matchup) -> dict:
    """Agrégats par matchup pour `_summary.csv`."""
    exploit_pos = mu.exploit[mu.exploit["edge"] > 0]
    risk_pos = mu.risks[mu.risks["edge"] > 0]
    row = {
        "X": mu.player_x, "Y": mu.player_y,
        "n_exploit": int(len(exploit_pos)), "n_risk": int(len(risk_pos)),
        "top_exploit_dir": None, "top_exploit_edge": np.nan, "top_exploit_impact": np.nan,
    }
    if len(exploit_pos):
        top = exploit_pos.iloc[0]
        row.update(
            top_exploit_dir=top["serve_direction"],
            top_exploit_edge=float(top["edge"]),
            top_exploit_impact=float(top["impact"]),
        )
    return row


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    refs, points, matches, players = build_environment(args)
    if len(players) < 2:
        print(f"Pas assez de joueurs (>= {args.min_serves} services).")
        return 1
    print(f"{len(players)} joueurs ; {len(players) * (len(players) - 1)} matchups.")

    print("Construction des modèles joueur...")
    models = {}
    stats = {}
    for name in players:
        models[name] = pm.build_player_model(name, refs, points, matches, min_samples=20)
        stats[name] = player_stats_row(models[name])

    os.makedirs(OUT_DIR, exist_ok=True)
    summaries = []
    for x in players:
        for y in players:
            if x == y:
                continue
            mu = engine.build_matchup(
                models[x], models[y], min_serve=20, min_return=20, min_freq=0.15
            )
            txt = report.render_report(mu, models[y], top_n=args.top_n)
            folder = os.path.join(OUT_DIR, f"{_slug(x)}_vs_{_slug(y)}")
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "report.md"), "w", encoding="utf-8") as f:
                f.write(txt)
            summaries.append(summary_row(mu))

    pd.DataFrame(summaries).to_csv(os.path.join(OUT_DIR, "_summary.csv"), index=False)
    pd.DataFrame.from_dict(stats, orient="index").to_csv(os.path.join(OUT_DIR, "_player_stats.csv"))
    print(f"[ok] {len(summaries)} rapports + _summary.csv + _player_stats.csv dans {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
