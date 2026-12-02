"""Construit les données statiques du site de visualisation des matchups (site/).

Parse les 90 `matchup/<X>_vs_<Y>/report.md` (générés par `src/matchup/report.py`,
format déterministe) en une structure JSON : texte du rapport (Blocs 1/2/3, prêt à
afficher) + grilles numériques dédiées aux heatmaps (direction de service, force de
retour, position de contact). Aucune dépendance : uniquement la stdlib.

Sortie : `site/data.js` (un seul fichier JS chargé en <script>, pas de fetch/CORS
à gérer si le site est ouvert en file://).

Usage : python3 scripts/build_site_data.py
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MATCHUP_DIR = ROOT / "matchup"
SITE_DIR = ROOT / "site"

_ITEM_RE = re.compile(r"([A-Za-zÀ-ÿ'\- ]+?)\s+(\d+)%(?:\s*\(n=(\d+)\))?")


def _parse_pct_items(s: str) -> list[dict]:
    """Parse une liste `label pct%[ (n=N)]` séparée par des virgules."""
    out = []
    for label, pct, n in _ITEM_RE.findall(s):
        out.append({"label": label.strip(), "pct": int(pct), "n": int(n) if n else None})
    return out


def _extract_serve_heatmap(text: str) -> dict:
    """Grille direction de service : contextes (côté/balle) × directions (%)."""
    block_m = re.search(
        r"## Service — tendances directionnelles\n(.*?)(?=\n## |\n# |\Z)", text, re.S
    )
    rows = []
    if block_m:
        pat = re.compile(
            r"- \*\*(deuce|ad) / (1st|2nd)\*\* : (.+?) \(n=(\d+)\) — prévisibilité ([^.\n]+)\."
        )
        for side, num, dirs, n_group, pred in pat.findall(block_m.group(1)):
            rows.append({
                "side": side, "num": num, "n_group": int(n_group),
                "predictability": pred.strip(), "directions": _parse_pct_items(dirs),
            })
    return {"rows": rows}


def _extract_return_heatmap(text: str) -> dict:
    """Grille force de retour : type de service (1er/2e) × direction subie (%)."""
    block_m = re.search(
        r"## Retour — force par type de service et direction subie\n(.*?)(?=\n## |\n# |\Z)",
        text, re.S,
    )
    rows = []
    if block_m:
        pat = re.compile(r"- \*\*(1er service|2e service)\*\* : (.+?) de points gagnés en retour\.")
        for num, dirs in pat.findall(block_m.group(1)):
            rows.append({"num": num, "directions": _parse_pct_items(dirs)})
    return {"rows": rows}


def _extract_off_def(text: str) -> list[dict]:
    """Distribution de la position de contact en échange (bande off/déf, %)."""
    m = re.search(r"Position de contact en échange : (.+?)\.", text)
    return _parse_pct_items(m.group(1)) if m else []


def _extract_palette(text: str) -> list[dict]:
    """Coup dominant par phase de jeu (filet / transition / construction / défense)."""
    pat = re.compile(r"- En phase ([^:]+) : (.+?) dominant \((\d+)%, n=(\d+)\)\.")
    return [
        {"phase": phase.strip(), "skill": skill.strip(), "pct": int(pct), "n": int(n)}
        for phase, skill, pct, n in pat.findall(text)
    ]


def _extract_pressure(text: str) -> dict | None:
    """Shot_IQ / VACC moyens, situation normale vs sous pression."""
    m1 = re.search(
        r"SQ moyen ([+-]?\d+\.\d+) ; sous pression ([+-]?\d+\.\d+) \(n=(\d+)\)", text
    )
    m2 = re.search(
        r"Coût décisionnel (\d+\.\d+) -> (\d+\.\d+) ; exécution \(VACC\) "
        r"([+-]?\d+\.\d+) -> ([+-]?\d+\.\d+)",
        text,
    )
    if not m1:
        return None
    out = {
        "sq_normal": float(m1.group(1)), "sq_pressure": float(m1.group(2)),
        "n_pressure": int(m1.group(3)),
    }
    if m2:
        out.update({
            "shot_iq_normal": float(m2.group(1)), "shot_iq_pressure": float(m2.group(2)),
            "vacc_normal": float(m2.group(3)), "vacc_pressure": float(m2.group(4)),
        })
    return out


_INLINE_BOLD = re.compile(r"\*\*(.+?)\*\*")


def _inline_md_to_html(s: str) -> str:
    return _INLINE_BOLD.sub(r"<strong>\1</strong>", s)


def _parse_generic(text: str) -> dict:
    """Parse générique en sections (# ) / sous-sections (## ) / intro (_..._) / puces (- )."""
    chunks = re.split(r"\n(?=# )", text.strip())
    header_chunk, *bloc_chunks = chunks

    header_lines = header_chunk.strip().splitlines()
    title = header_lines[0].lstrip("# ").strip()
    subtitle = ""
    if len(header_lines) > 1 and header_lines[1].strip().startswith("_"):
        subtitle = header_lines[1].strip().strip("_")

    blocs = []
    for chunk in bloc_chunks:
        lines = chunk.strip().splitlines()
        heading = lines[0].lstrip("# ").strip()
        rest = lines[1:]
        intro = ""
        if rest and rest[0].strip().startswith("_"):
            intro = rest[0].strip().strip("_")
            rest = rest[1:]
        body = "\n".join(rest)
        subsections = []
        sub_chunks = re.split(r"\n(?=## )", body.strip())
        for sc in sub_chunks:
            sc = sc.strip()
            if not sc:
                continue
            sub_lines = sc.splitlines()
            sub_heading = sub_lines[0].lstrip("# ").strip()
            sub_rest = sub_lines[1:]
            sub_intro = ""
            if sub_rest and sub_rest[0].strip().startswith("_") and not sub_rest[0].strip().startswith("- "):
                sub_intro = sub_rest[0].strip().strip("_")
                sub_rest = sub_rest[1:]
            bullets, groups, cur_group = [], [], None
            for ln in sub_rest:
                ln = ln.strip()
                if not ln:
                    continue
                if ln.startswith("- "):
                    item = _inline_md_to_html(ln[2:].strip())
                    if cur_group is not None:
                        cur_group["items"].append(item)
                    else:
                        bullets.append(item)
                elif ln.startswith("**") and ln.endswith(":**"):
                    cur_group = {"label": _inline_md_to_html(ln), "items": []}
                    groups.append(cur_group)
            subsections.append({
                "heading": sub_heading, "intro": sub_intro, "bullets": bullets, "groups": groups,
            })
        blocs.append({"heading": heading, "intro": intro, "subsections": subsections})

    return {"title": title, "subtitle": subtitle, "blocs": blocs}


def build() -> dict:
    # Le CSV a pour première colonne le nom du joueur sans en-tête explicite ("") ;
    # on s'appuie sur les positions de colonnes plutôt que sur `DictReader`.
    players_stats = {}
    with open(MATCHUP_DIR / "_player_stats.csv", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            name = row[0]
            players_stats[name] = {
                header[i]: (float(v) if i > 0 else v) for i, v in enumerate(row)
            }
            players_stats[name].pop(header[0], None)
            players_stats[name]["n_serves"] = int(float(players_stats[name]["n_serves"]))
            players_stats[name]["n_returns"] = int(float(players_stats[name]["n_returns"]))

    players = sorted(players_stats.keys())

    matchups = {}
    dirs = sorted(p for p in MATCHUP_DIR.iterdir() if p.is_dir())
    for d in dirs:
        report_path = d / "report.md"
        if not report_path.exists():
            continue
        text = report_path.read_text(encoding="utf-8")
        parts = d.name.split("_vs_")
        if len(parts) != 2:
            continue
        x, y = parts[0].replace("_", " "), parts[1].replace("_", " ")
        key = f"{x}|{y}"
        matchups[key] = {
            "x": x,
            "y": y,
            "report": _parse_generic(text),
            "heatmaps": {
                "serve": _extract_serve_heatmap(text),
                "return": _extract_return_heatmap(text),
                "offDef": _extract_off_def(text),
                "palette": _extract_palette(text),
                "pressure": _extract_pressure(text),
            },
        }

    return {"players": players, "playerStats": players_stats, "matchups": matchups}


def main() -> None:
    data = build()
    out = SITE_DIR / "data.js"
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    out.write_text(
        "// Généré par scripts/build_site_data.py — ne pas éditer à la main.\n"
        f"window.TENNIS_DATA = {payload};\n",
        encoding="utf-8",
    )
    print(f"{len(data['matchups'])} matchups, {len(data['players'])} joueurs -> {out}")


if __name__ == "__main__":
    main()
