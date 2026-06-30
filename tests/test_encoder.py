"""Tests du décodage des séquences MCP (`src/data/encoder.py`).

Couvre le tokenizer `parse_sequence`, la classification de point
`classify_point` (issue, vainqueur, indicateurs dérivés) et la projection
`encode_action`. Les cas sont construits à partir de la notation réelle MCP.
"""

import pandas as pd

from src.data import encoder


# --- parse_sequence --------------------------------------------------------

def test_parse_empty_sequence():
    assert encoder.parse_sequence("") == []
    assert encoder.parse_sequence("   ") == []


def test_parse_serve_only_ace():
    events = encoder.parse_sequence("6*")
    assert len(events) == 1
    assert events[0]["shot_type"] == "serve"
    assert events[0]["direction"] == "t"
    assert events[0]["ending"] == "winner"


def test_parse_rally_shot_attributes():
    # Service large, coup droit milieu profond, position d'approche.
    events = encoder.parse_sequence("4f29+")
    assert [e["shot_type"] for e in events] == ["serve", "forehand"]
    fh = events[1]
    assert fh["direction"] == "middle"
    assert fh["depth"] == "deep"
    assert fh["position"] == "approach"


def test_parse_attaches_error_placement_and_ending_to_last_shot():
    events = encoder.parse_sequence("4f29b2b2s1f1f2b2@")
    assert events[0]["shot_type"] == "serve"
    last = events[-1]
    assert last["shot_type"] == "backhand"
    assert last["ending"] == "unforced"


def test_parse_error_placement_before_ending():
    # Coup droit qui part long (d) sur faute forcée (#).
    events = encoder.parse_sequence("4f2d#")
    last = events[-1]
    assert last["error_placement"] == "deep"
    assert last["ending"] == "forced"


def test_parse_tolerates_unknown_chars():
    # 'S' et ';' sont des artefacts de charting : ignorés sans planter.
    events = encoder.parse_sequence("4;f2S2")
    assert events[0]["shot_type"] == "serve"
    assert any(e["shot_type"] == "forehand" for e in events)


# --- classify_point : issues de point --------------------------------------

def test_classify_ace():
    c = encoder.classify_point("6*", "")
    assert c["is_ace"] is True
    assert c["is_unret"] is True
    assert c["first_in"] is True
    assert c["winner_role"] == "server"


def test_classify_service_winner_is_unret_not_ace():
    # Service suivi directement de '#' = retour forcé/manqué -> serveur gagne.
    c = encoder.classify_point("6#", "")
    assert c["is_ace"] is False
    assert c["is_unret"] is True
    assert c["is_forced"] is True
    assert c["winner_role"] == "server"


def test_classify_double_fault():
    c = encoder.classify_point("4n", "6w")
    assert c["first_in"] is False
    assert c["is_double"] is True
    assert c["deciding_serve"] == "2nd"
    assert c["winner_role"] == "returner"


def test_classify_second_serve_in_play():
    # 1er service faute (4n), 2nd service joué et gagné en échange.
    c = encoder.classify_point("4n", "6f1b3*")
    assert c["first_in"] is False
    assert c["is_double"] is False
    assert c["deciding_serve"] == "2nd"
    assert c["is_rally_winner"] is True
    # 3 coups (service, retour, coup serveur) -> dernier frappeur = serveur.
    assert c["winner_role"] == "server"


def test_classify_rally_unforced_error_loses():
    # service, retour (f1, retourneur), revers serveur faute non-forcée.
    c = encoder.classify_point("4f1b3@", "")
    assert c["is_unforced"] is True
    assert c["n_shots"] == 3  # dernier coup = serveur
    assert c["winner_role"] == "returner"


def test_classify_rally_winner_excludes_ace():
    c = encoder.classify_point("4f1b3*", "")
    assert c["is_ace"] is False
    assert c["is_rally_winner"] is True
    assert c["winner_role"] == "server"


def test_classify_rally_count_excludes_error_shot():
    # 8 tokens dont le dernier est une faute -> 7 coups réussis comptés.
    c = encoder.classify_point("4f29b2b2s1f1f2b2@", "")
    assert c["n_shots"] == 8
    assert c["rally_count"] == 7


def test_classify_rally_count_winner_counts_all_shots():
    c = encoder.classify_point("4f1b3*", "")
    assert c["rally_count"] == c["n_shots"] == 3


def test_classify_undecodable_returns_none_winner():
    c = encoder.classify_point("S", "")
    assert c["winner_role"] is None


# --- derive_point_features -------------------------------------------------

def test_derive_point_features_columns_and_values():
    points = pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m1"],
            "Pt": [1, 2, 3],
            "Svr": [1, 1, 2],
            "PtWinner": [1, 2, 2],
            "1st": ["6*", "4n", "6f1b3@"],
            "2nd": ["", "6w", ""],
        }
    )
    out = encoder.derive_point_features(points)
    for col in (
        "first_in", "is_ace", "is_double", "is_unret",
        "is_rally_winner", "is_forced", "is_unforced", "rally_count",
        "Ret", "is_svr_winner",
    ):
        assert col in out.columns

    # Ligne 0 : ace de Player1 au service.
    assert bool(out.loc[0, "is_ace"]) is True
    # Ret = autre joueur que le serveur.
    assert list(out["Ret"]) == [2, 2, 1]
    # is_svr_winner cohérent avec PtWinner == Svr.
    assert list(out["is_svr_winner"]) == [1, 0, 1]
    # Ligne 1 : double faute (4n puis 6w).
    assert bool(out.loc[1, "is_double"]) is True


# --- encode_action ---------------------------------------------------------

def test_encode_action_maps_attributes():
    shot = {"shot_type": "forehand", "direction": "middle", "depth": "deep"}
    action = encoder.encode_action(shot)
    assert action["shot_type"] == "forehand"
    assert action["direction"] == "middle"
    assert action["target_zone"] == "middle/deep"


def test_encode_action_serve_without_zone():
    action = encoder.encode_action({"shot_type": "serve", "direction": None})
    assert action["target_zone"] is None


# --- encode_rally ----------------------------------------------------------

def test_encode_rally_explodes_points_to_shots():
    points = pd.DataFrame(
        {
            "match_id": ["m1", "m1"],
            "Pt": [1, 2],
            "1st": ["6*", "4f1b3*"],
            "2nd": ["", ""],
        }
    )
    long = encoder.encode_rally(points)
    # Point 1 : 1 coup (service). Point 2 : 3 coups.
    assert len(long) == 4
    assert set(long["shot_index"]) == {0, 1, 2}
    assert (long[long["Pt"] == 1]["shot_index"] == 0).all()


# --- off_def_band (J17) ----------------------------------------------------

def test_off_def_band_is_ordinal():
    assert encoder.OFF_DEF_RANK["repousse"] < encoder.OFF_DEF_RANK["neutre"]
    assert encoder.OFF_DEF_RANK["neutre"] < encoder.OFF_DEF_RANK["dans_le_court"]
    assert encoder.OFF_DEF_RANK["dans_le_court"] < encoder.OFF_DEF_RANK["filet"]


def test_off_def_band_classification_rules():
    band = encoder.classify_off_def_band
    # Service : neutre par convention.
    assert band({"shot_type": "serve"}) == "neutre"
    # Volée / coup au filet -> filet (le plus offensif).
    assert band({"shot_type": "volley"}) == "filet"
    assert band({"shot_type": "forehand", "position": "net"}) == "filet"
    # Coup d'approche -> dans le court.
    assert band({"shot_type": "forehand", "position": "approach"}) == "dans_le_court"
    # Marqueur baseline explicite -> neutre (pas écrasé par la profondeur reçue).
    assert band({"shot_type": "backhand", "position": "baseline"},
                {"shot_type": "forehand", "depth": "deep"}) == "neutre"
    # Lob -> défensif.
    assert band({"shot_type": "lob"}) == "repousse"
    # Proxy par profondeur du coup reçu : profond -> repoussé ; court -> dans le court.
    assert band({"shot_type": "forehand"}, {"shot_type": "backhand", "depth": "deep"}) == "repousse"
    assert band({"shot_type": "forehand"}, {"shot_type": "backhand", "depth": "shallow"}) == "dans_le_court"
    # Coup de fond sans indice -> neutre.
    assert band({"shot_type": "forehand"}, {"shot_type": "backhand"}) == "neutre"


def test_off_def_band_distribution_net_rare_neutral_dominant():
    # Échanges majoritairement de fond (neutre), avec de rares montées au filet.
    baseline_rally = "4f1b3f1b3f1b3*"      # service + 6 coups de fond sans indice -> neutre
    net_point = "4f1v1*"                    # service + CD + volée gagnante (1 filet)
    points = pd.DataFrame(
        {
            "match_id": ["m1"] * 6,
            "Pt": list(range(1, 7)),
            "1st": [baseline_rally] * 5 + [net_point],
            "2nd": [""] * 6,
        }
    )
    long = encoder.encode_rally(points)
    assert "off_def_band" in long.columns
    counts = long["off_def_band"].value_counts()
    # neutre domine largement ; filet est rare (une seule volée).
    assert counts.idxmax() == "neutre"
    assert counts.get("filet", 0) == 1
    assert counts["neutre"] > counts.get("filet", 0)
