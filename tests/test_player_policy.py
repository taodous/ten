"""Tests des profils situationnels joueur J6 (`src/models/player_policy.py`).

Couvre l'identité des joueurs, l'attribution des coups au frappeur, le côté de
service, et les tables de profil service / échange (effectifs + fréquences).
"""

import pandas as pd
import pytest

from src.models import player_policy as pp


def _matches():
    # Métadonnées avec un doublon de match_id pour tester le dédoublonnage.
    return pd.DataFrame(
        {
            "match_id": ["m1", "m1"],
            "Player 1": ["Alice", "Alice"],
            "Player 2": ["Bob", "Bob"],
        }
    )


def _points():
    # Alice = Player1, Bob = Player2.
    return pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m1"],
            "Pt": [1, 2, 3],
            "Set1": [0, 0, 0], "Set2": [0, 0, 0],
            "Gm1": [0, 0, 0], "Gm2": [0, 0, 0],
            "Pts": ["0-0", "15-0", "0-0"],
            "TbSet": [0, 0, 0],
            "Svr": [1, 1, 2],                         # Alice, Alice, Bob
            "1st": ["6f1b3f2*", "4r2*", "5b2*"],      # T / wide / body
            "2nd": ["", "", ""],
            "PtWinner": [1, 1, 2],
        }
    )


# --- attach_player_identity ------------------------------------------------

def test_attach_player_identity_dedupes_and_orients():
    df = pp.attach_player_identity(_points(), _matches())
    assert len(df) == 3                              # pas de duplication via le merge
    assert list(df["server_name"]) == ["Alice", "Alice", "Bob"]
    assert list(df["returner_name"]) == ["Bob", "Bob", "Alice"]


# --- _serve_side -----------------------------------------------------------

def test_serve_side_parity():
    srv = pd.Series([0, 1, 2, 3])
    ret = pd.Series([0, 0, 1, 3])  # totaux : 0, 1, 3, 6
    sides = pp._serve_side(srv, ret)
    assert list(sides) == ["deuce", "ad", "ad", "deuce"]


# --- build_shot_table ------------------------------------------------------

def test_build_shot_table_attribution():
    shots = pp.build_shot_table(_points(), _matches())

    # Point 1 : Alice sert côté deuce au T ; son revers (index 2) va côté revers.
    p1 = shots[shots["Pt"] == 1].sort_values("shot_index")
    serve = p1.iloc[0]
    assert serve["hitter"] == "Alice" and serve["role"] == "server"
    assert serve["direction"] == "t" and serve["serve_side"] == "deuce"

    bh = p1[p1["shot_index"] == 2].iloc[0]
    assert bh["hitter"] == "Alice" and bh["role"] == "server"
    assert bh["shot_type"] == "backhand" and bh["direction"] == "bh_side"

    # Le retour (index 1) est frappé par Bob (retourneur).
    ret = p1[p1["shot_index"] == 1].iloc[0]
    assert ret["hitter"] == "Bob" and ret["role"] == "returner"


def test_build_shot_table_serve_side_from_score():
    shots = pp.build_shot_table(_points(), _matches())
    # Point 2 : Alice sert à 15-0 -> côté avantage.
    serve2 = shots[(shots["Pt"] == 2) & (shots["shot_index"] == 0)].iloc[0]
    assert serve2["serve_side"] == "ad" and serve2["direction"] == "wide"


def test_build_shot_table_empty():
    empty = _points().iloc[0:0]
    out = pp.build_shot_table(empty, _matches())
    assert len(out) == 0
    assert "hitter" in out.columns and "serve_side" in out.columns


# --- profils agrégés -------------------------------------------------------

def test_serve_direction_profile_freqs_sum_to_one():
    shots = pp.build_shot_table(_points(), _matches())
    prof = pp.serve_direction_profile(shots, "Alice")
    # Alice sert 2 points : deuce/T et ad/wide.
    deuce = prof[(prof["serve_side"] == "deuce") & (prof["serve_num"] == "1st")]
    assert deuce.iloc[0]["direction"] == "t"
    assert deuce["freq"].sum() == pytest.approx(1.0)
    # Chaque contexte (côté × balle) somme à 1.
    for _, grp in prof.groupby(["serve_side", "serve_num"]):
        assert grp["freq"].sum() == pytest.approx(1.0)


def test_rally_direction_profile_excludes_serve_and_return():
    shots = pp.build_shot_table(_points(), _matches())
    prof = pp.rally_direction_profile(shots, "Alice")
    # Seul coup d'échange d'Alice (index >= 2) : un revers côté revers.
    assert set(prof["shot_type"]) == {"backhand"}
    row = prof.iloc[0]
    assert row["direction"] == "bh_side" and row["n"] == 1


def test_min_samples_filters_small_groups():
    shots = pp.build_shot_table(_points(), _matches())
    # Avec un seuil élevé, aucun contexte ne survit.
    assert len(pp.serve_direction_profile(shots, "Alice", min_samples=99)) == 0


def test_build_profile_counts():
    prof = pp.build_profile(_points(), _matches(), "Alice", min_samples=1)
    assert prof.player == "Alice"
    assert prof.n_serves == 2          # Pt1 + Pt2
    assert prof.n_rally_shots == 1     # un revers d'échange
    assert not prof.serve.empty and not prof.rally.empty


# --- J7 : extraction des décisions -----------------------------------------

def test_serve_decisions_drops_unknown_direction():
    shots = pd.DataFrame(
        {
            "match_id": ["m"] * 3,
            "shot_index": [0, 0, 2],
            "hitter": ["A", "A", "A"],
            "shot_type": ["serve", "serve", "forehand"],
            "direction": ["wide", "unknown", "fh_side"],
            "serve_side": ["deuce", "ad", "deuce"],
            "serve_num": ["1st", "1st", "1st"],
        }
    )
    dec = pp.serve_decisions(shots)
    assert list(dec["direction"]) == ["wide"]   # service inconnu + non-service exclus


def test_rally_decisions_excludes_serve_and_return():
    shots = pd.DataFrame(
        {
            "match_id": ["m"] * 4,
            "shot_index": [0, 1, 2, 3],
            "hitter": ["A", "B", "A", "B"],
            "shot_type": ["serve", "forehand", "backhand", "forehand"],
            "direction": ["t", "fh_side", "bh_side", "middle"],
        }
    )
    dec = pp.rally_decisions(shots)
    # Service (index 0) et retour (index 1) exclus : restent le revers de A et
    # le coup droit de B (index 2 et 3).
    assert len(dec) == 2
    assert set(zip(dec["hitter"], dec["shot_type"])) == {("A", "backhand"), ("B", "forehand")}


# --- J7 : BCPolicy (lissage, distribution) ---------------------------------

def _ctx_events(ctx_action_pairs):
    return pd.DataFrame(ctx_action_pairs, columns=["ctx", "a"])


def test_proba_is_distribution_and_positive():
    events = _ctx_events([("d", "wide")] * 10 + [("d", "t")] * 5)
    pol = pp.fit_population_policy(events, ["ctx"], "a", pp.SERVE_DIR_VOCAB, alpha=5.0)
    dist = pol.action_distribution({"ctx": "d"})
    assert abs(sum(dist.values()) - 1.0) < 1e-12
    assert all(v > 0 for v in dist.values())          # lissage -> strictement positif
    assert dist["wide"] > dist["t"] > dist["body"]    # respecte les fréquences


def test_unknown_context_falls_back_to_prior():
    events = _ctx_events([("d", "wide")] * 10)
    pol = pp.fit_population_policy(events, ["ctx"], "a", pp.SERVE_DIR_VOCAB, alpha=5.0)
    import numpy as np
    # Contexte jamais vu -> marginale (priori de la population).
    assert np.allclose(pol.proba_vec(("zzz",)), pol.marginal_)


def test_large_alpha_pulls_player_toward_population():
    import numpy as np
    pop_events = _ctx_events([("d", "wide")] * 50 + [("d", "t")] * 50)
    population = pp.fit_population_policy(pop_events, ["ctx"], "a", pp.SERVE_DIR_VOCAB, alpha=2.0)
    alice = _ctx_events([("d", "wide")] * 20)
    strong = pp.fit_policy(alice, population, alpha=10_000.0)
    # Avec un lissage très fort, la policy joueur colle à la population.
    assert np.allclose(strong.proba_vec(("d",)), population.proba_vec(("d",)), atol=1e-3)


def test_player_policy_beats_population_when_behavior_differs():
    # Population : 50/50 wide/t en deuce. Alice : toujours wide.
    pop_events = _ctx_events([("d", "wide")] * 100 + [("d", "t")] * 100)
    population = pp.fit_population_policy(pop_events, ["ctx"], "a", pp.SERVE_DIR_VOCAB, alpha=5.0)
    alice_train = _ctx_events([("d", "wide")] * 80)
    alice = pp.fit_policy(alice_train, population, alpha=5.0)

    test = _ctx_events([("d", "wide")] * 20)
    assert alice.log_loss(test) < population.log_loss(test)   # π_p mieux calibrée


def test_evaluate_player_policy_structure_and_gain():
    # 8 matchs : Alice joue toujours "wide" en deuce ; Bob fait 50/50.
    rows = []
    for mid in range(8):
        rows += [{"match_id": f"m{mid}", "hitter": "Alice", "ctx": "d", "a": "wide"}] * 6
        rows += [{"match_id": f"m{mid}", "hitter": "Bob", "ctx": "d", "a": "wide"}] * 3
        rows += [{"match_id": f"m{mid}", "hitter": "Bob", "ctx": "d", "a": "t"}] * 3
    dec = pd.DataFrame(rows)
    res = pp.evaluate_player_policy(
        dec, "Alice", pp.SERVE_DIR_VOCAB, ["ctx"], action_col="a", alpha=5.0
    )
    for key in ("player", "n_train", "n_test", "logloss_population", "logloss_player", "gain"):
        assert key in res
    assert res["n_test"] > 0
    assert res["gain"] > 0                                   # Alice plus prévisible que la population


# --- J18 : taxonomie de palette --------------------------------------------

def test_shot_palette_classification():
    sp = pp.shot_palette
    assert sp("serve", None, "neutre", 0) == ("service", "service")
    assert sp("forehand", None, "neutre", 1) == ("retour", "retour")
    assert sp("volley", "net", "filet", 4) == ("filet", "volee")
    assert sp("overhead", None, "filet", 4) == ("filet", "smash")
    # Approche : monter en avançant -> phase transition, compétence approche.
    assert sp("forehand", "approach", "dans_le_court", 2) == ("transition", "approche")
    # Adversaire au filet (coup précédent) -> passing.
    assert sp("backhand", None, "repousse", 3, prev_off_def_band="filet")[1] == "passing"
    # Initiative au fond sans monter -> construction / coup de fond.
    assert sp("forehand", None, "dans_le_court", 2) == ("construction", "cd_fond")
    assert sp("backhand", None, "neutre", 2) == ("neutre", "revers_fond")
    assert sp("backhand_dropshot", None, "neutre", 4)[1] == "amorti"


def _palette_shots():
    """Coups synthétiques : un joueur de filet (Net) et un joueur de fond (Base)."""
    rows = []

    def add(hitter, pt, shots):
        for i, (st, pos, band) in enumerate(shots):
            rows.append(
                {"match_id": "m1", "Pt": pt, "shot_index": i, "hitter": hitter,
                 "shot_type": st, "position": pos, "off_def_band": band}
            )

    # Coups offensifs du serveur aux index PAIRS (>=2) ; index impairs = fillers.
    for pt in range(1, 6):       # Net : service, approche (idx 2), volée (idx 4)
        add("Net", pt, [("serve", None, "neutre"),
                        ("backhand", None, "neutre"),
                        ("forehand", "approach", "dans_le_court"),
                        ("backhand", None, "neutre"),
                        ("volley", "net", "filet")])
    for pt in range(6, 11):      # Base : longs échanges de fond
        add("Base", pt, [("serve", None, "neutre"),
                         ("backhand", None, "neutre"),
                         ("forehand", None, "neutre"),
                         ("backhand", None, "neutre"),
                         ("forehand", None, "neutre")])
    return pd.DataFrame(rows)


def test_palette_profile_net_player_more_volley_and_approach():
    shots = _palette_shots()
    net = pp.palette_profile(shots, "Net")
    base = pp.palette_profile(shots, "Base")

    def skill_share(prof, skill):
        tot = prof["n"].sum()
        return prof[prof["skill_type"] == skill]["n"].sum() / tot if tot else 0.0

    # L'attaquant au filet a une part de volée ET d'approche supérieure au fond.
    assert skill_share(net, "volee") > skill_share(base, "volee")
    assert skill_share(net, "approche") > skill_share(base, "approche")
    assert skill_share(base, "volee") == 0.0
    # Le profil expose bien fréquence par phase (somme des freq d'une phase = 1).
    one_phase = net[net["game_phase"] == "filet"]
    assert one_phase["freq"].sum() == pytest.approx(1.0)
