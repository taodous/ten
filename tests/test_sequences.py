"""Tests des séquences tactiques (`src/models/sequences.py`, J20).

Couvre la trajectoire de valeur par coup (télescopage), l'orientation vers le
joueur de référence, la valeur de séquence agrégée et la décomposition portée.
"""

import numpy as np
import pandas as pd
import pytest

from src.models import player_policy as pp
from src.models import sequences, shot_quality


def _matches():
    return pd.DataFrame(
        {
            "match_id": ["m"],
            "Player 1": ["Alice"],
            "Player 2": ["Bob"],
        }
    )


def _points():
    # Alice = Player1 (sert Pt1, Pt2) ; Bob = Player2 (sert Pt3).
    return pd.DataFrame(
        {
            "match_id": ["m"] * 3,
            "Pt": [1, 2, 3],
            "Set1": [0, 0, 0], "Set2": [0, 0, 0],
            "Gm1": [0, 1, 2], "Gm2": [0, 0, 0],
            "Pts": ["0-0", "0-0", "0-0"],
            "TbSet": [0, 0, 0],
            "Svr": [1, 1, 2],
            # Pt1 : Alice sert et gagne (winner au coup 3, impair = serveur).
            # Pt2 : Alice sert, faute non-forcée d'Alice au coup 5 -> Bob gagne.
            # Pt3 : Bob sert et gagne (winner au coup 3).
            "1st": ["4f1b3*", "4f1b3f1b3@", "4b3f1*"],
            "2nd": ["", "", ""],
            "PtWinner": [1, 2, 2],
        }
    )


def test_shot_value_table_telescopes_per_point():
    pts = _points()
    model = shot_quality.RallyValueModel(min_samples=1).fit(pts)
    vt = sequences.shot_value_table(pts, p1_serve=0.65, p1_return=0.40, model=model)
    for pt, g in vt.groupby("Pt"):
        row = pts[pts["Pt"] == pt].iloc[0]
        server_won = 1.0 if row["PtWinner"] == row["Svr"] else 0.0
        assert g["dv"].sum() == pytest.approx(server_won - model.base)


def test_terminal_shot_positive_for_the_point_winner():
    pts = _points()
    vt = sequences.shot_value_table(pts, p1_serve=0.65, p1_return=0.40)
    for pt, g in vt.groupby("Pt"):
        winner = int(pts[pts["Pt"] == pt].iloc[0]["PtWinner"])
        term = g.sort_values("shot_index0").iloc[-1]
        dv_winner = term["dv"] if int(term["server"]) == winner else -term["dv"]
        assert dv_winner > 0                      # le coup décisif profite au vainqueur


def _valued():
    pts, mts = _points(), _matches()
    shots = pp.build_shot_table(pts, mts)
    vt = sequences.shot_value_table(pts, p1_serve=0.65, p1_return=0.40)
    return sequences.attach_context(vt, shots, pts), pts


def test_extract_pairs_seq_value_and_reference_filter():
    valued, _ = _valued()
    pairs = sequences.extract_pairs(valued, "Alice")
    assert len(pairs) > 0
    assert (pairs["reference"] == "Alice").all()
    # Valeur de séquence = somme des deux Δv orientés.
    assert np.allclose(pairs["seq_value"], pairs["dv_1"] + pairs["dv_2"])
    # Le premier coup de chaque paire est bien frappé par la référence.
    hits = valued.set_index(["match_id", "Pt", "shot_index0"])["hitter"]
    for r in pairs.itertuples():
        assert hits.loc[(r.match_id, r.Pt, r.shot_index0)] == "Alice"


def test_reference_orientation_flips_value():
    valued, _ = _valued()
    # Coup d'Alice servant (Pt1, shot 0). Orienté Alice = +dv ; orienté Bob = -dv.
    serve = valued[(valued["Pt"] == 1) & (valued["shot_index0"] == 0)].iloc[0]
    pairs_a = sequences.extract_pairs(valued, "Alice")
    pa = pairs_a[(pairs_a["Pt"] == 1) & (pairs_a["shot_index0"] == 0)].iloc[0]
    assert pa["dv_1"] == pytest.approx(serve["dv"])           # Alice a servi -> +dv
    # Pour Bob (retourneur ici), ce coup ne démarre aucune paire (1er coup != Bob).
    pairs_b = sequences.extract_pairs(valued, "Bob")
    assert ((pairs_b["Pt"] == 1) & (pairs_b["shot_index0"] == 0)).sum() == 0
    # Mais le retour de Bob (Pt1, shot 1) démarre une paire orientée Bob = +dv,
    # alors qu'orienté Alice ce même coup est négatif (-dv).
    ret = valued[(valued["Pt"] == 1) & (valued["shot_index0"] == 1)].iloc[0]
    pb = pairs_b[(pairs_b["Pt"] == 1) & (pairs_b["shot_index0"] == 1)].iloc[0]
    assert pb["dv_1"] == pytest.approx(-ret["dv"])            # Bob retourne -> oriente -dv serveur


def test_attach_pair_decomposition_and_summary():
    valued, _ = _valued()
    pairs = sequences.extract_pairs(valued, "Alice")
    # Décomposition synthétique par coup (identité SQ = VACC - Shot_IQ respectée).
    decomp = pairs[["match_id", "Pt", "shot_index0"]].copy()
    decomp["shot_iq"] = 0.02
    decomp["vacc"] = 0.05
    decomp["sq"] = decomp["vacc"] - decomp["shot_iq"]
    out = sequences.attach_pair_decomposition(pairs, decomp)
    assert {"shot_iq_1", "vacc_1", "sq_1"} <= set(out.columns)
    assert np.allclose(out["sq_1"], out["vacc_1"] - out["shot_iq_1"])
    # Agrégation par compétence du coup de référence.
    summ = sequences.summarize_pairs(pairs, ["skill_1"], min_count=1)
    assert {"skill_1", "n", "mean_value"} <= set(summ.columns)
    assert summ["n"].sum() == len(pairs)


def test_extract_pairs_empty():
    empty = pd.DataFrame(columns=["match_id", "Pt", "shot_index0", "hitter", "server_name", "dv"])
    out = sequences.extract_pairs(empty, "Alice")
    assert len(out) == 0
    assert list(out.columns) == sequences.PAIR_COLS


# --- J21 : repli hiérarchique ----------------------------------------------

def test_hierarchical_fallback_retained_levels():
    rows = []

    def add(phase, imp, val, k):
        rows.extend([{"phase_1": phase, "importance": imp, "seq_value": val}] * k)

    add("neutre", "low", 0.2, 40)     # cellule peuplée -> niveau COMPLET
    add("neutre", "high", 0.9, 5)     # cellule rare mais phase neutre (45) -> CONTEXTE
    add("defense", "low", -0.5, 3)    # phase defense (3) trop rare -> GLOBAL
    pairs = pd.DataFrame(rows)

    out = sequences.hierarchical_sequence_value(
        pairs, ["phase_1"], "importance", threshold=30
    )
    level = out.set_index(["phase_1", "importance"])["context_level"].to_dict()
    assert level[("neutre", "low")] == "complet"
    assert level[("neutre", "high")] == "contexte"        # repli : phase seule
    assert level[("defense", "low")] == "global"          # repli : global

    # Niveau global -> valeur = moyenne globale.
    gval = out[out["context_level"] == "global"]["value"].iloc[0]
    assert gval == pytest.approx(pairs["seq_value"].mean())
    # Niveau complet -> reflète la cellule (~0.2), pas la valeur rare voisine (0.9).
    cval = out[(out["phase_1"] == "neutre") & (out["importance"] == "low")]["value"].iloc[0]
    assert abs(cval - 0.2) < 0.1
    # La cellule rare et le global ne sont PAS lus à leur valeur brute trompeuse.
    hi = out[(out["phase_1"] == "neutre") & (out["importance"] == "high")]["value"].iloc[0]
    assert hi != pytest.approx(0.9)


# --- J22 : détection hybride de patterns ------------------------------------

def _net_point_match():
    matches = pd.DataFrame({"match_id": ["m"], "Player 1": ["Alice"], "Player 2": ["Bob"]})
    # Alice sert (4), Bob retourne (b3), Alice approche (f1+), Bob (b2), Alice volée gagnante (v3).
    # Coups d'Alice : service (idx0), approche (idx2), volée (idx4).
    points = pd.DataFrame(
        {
            "match_id": ["m"], "Pt": [1],
            "Set1": [0], "Set2": [0], "Gm1": [0], "Gm2": [0],
            "Pts": ["0-0"], "TbSet": [0], "Svr": [1],
            "1st": ["4b3f1+b2v3*"], "2nd": [""], "PtWinner": [1],
        }
    )
    return points, matches


def test_named_catalog_detects_known_patterns():
    points, matches = _net_point_match()
    shots = pp.build_shot_table(points, matches)
    pat = sequences.detect_named_patterns(shots, "Alice", min_count=1)
    found = set(pat["pattern"])
    # serve -> approche = serve+1 ; approche -> volée = montée au filet.
    assert "serve+1" in found
    assert "approche->volee" in found
    # Bob n'a joué que des coups de fond -> aucun pattern de filet.
    pat_bob = sequences.detect_named_patterns(shots, "Bob", min_count=1)
    assert "approche->volee" not in set(pat_bob["pattern"])


def test_emergent_ngrams_respect_floor():
    points, matches = _net_point_match()
    shots = pp.build_shot_table(points, matches)
    # Sous le plancher (une seule occurrence de chaque n-gramme) -> rien.
    assert len(sequences.detect_emergent_ngrams(shots, "Alice", floor=30)) == 0
    # Plancher abaissé -> les enchaînements d'Alice émergent.
    low = sequences.detect_emergent_ngrams(shots, "Alice", floor=1)
    assert len(low) >= 1
    assert {"ngram", "n"} <= set(low.columns)
    assert (low["n"] >= 1).all()
