"""Tests de la politique idéale π* (`src/models/ideal_player.py`, J41, ADR-008).

Couvre : validité de distribution (∑=1, ≥0), concentration de masse sur les hautes
`V(a|s)`, limites en température (`τ→0` = argmax, `τ` grand = uniforme sur support),
et restriction STRICTE au support de population (aucune action fantôme).
"""

import numpy as np
import pandas as pd
import pytest

from src.models import action_value as av
from src.models import ideal_player as ip
from src.models import player_policy as pp


CTX = ["serve_side", "serve_num"]


def _serve_events(n_wide_win, n_wide_loss, n_t_win, n_t_loss):
    """Décisions de service : `wide` et `t` observés, `body` JAMAIS joué."""
    rows = []
    rows += [{"serve_side": "d", "serve_num": "1st", "direction": "wide", "striker_won": 1.0}] * n_wide_win
    rows += [{"serve_side": "d", "serve_num": "1st", "direction": "wide", "striker_won": 0.0}] * n_wide_loss
    rows += [{"serve_side": "d", "serve_num": "1st", "direction": "t", "striker_won": 1.0}] * n_t_win
    rows += [{"serve_side": "d", "serve_num": "1st", "direction": "t", "striker_won": 0.0}] * n_t_loss
    return pd.DataFrame(rows)


def _fit_value(events, alpha=1.0, beta=1.0):
    return av.fit_action_value(events, CTX, "direction", pp.SERVE_DIR_VOCAB, alpha=alpha, beta=beta)


# --- population_support ----------------------------------------------------

def test_population_support_only_observed_actions():
    ev = _serve_events(50, 50, 30, 70)
    support = ip.population_support(ev, CTX, "direction", pp.SERVE_DIR_VOCAB)
    assert support[("d", "1st")] == {"wide", "t"}  # body jamais joué -> absent


def test_population_support_ignores_out_of_vocab():
    ev = pd.DataFrame(
        {"serve_side": ["d", "d"], "serve_num": ["1st", "1st"],
         "direction": ["wide", "unknown"], "striker_won": [1.0, 0.0]}
    )
    support = ip.population_support(ev, CTX, "direction", pp.SERVE_DIR_VOCAB)
    assert support[("d", "1st")] == {"wide"}


# --- π* : distribution valide et restreinte au support ---------------------

def test_ideal_is_valid_distribution():
    ev = _serve_events(80, 20, 20, 80)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)
    vec = ideal.proba_vec(("d", "1st"))
    assert vec is not None
    assert np.all(vec >= 0.0)
    assert vec.sum() == pytest.approx(1.0)


def test_ideal_restricted_to_population_support():
    # body n'est jamais joué -> π* ne doit lui donner AUCUNE masse (support ⊆ pop).
    ev = _serve_events(80, 20, 20, 80)
    ideal = ip.build_ideal_policy(_fit_value(ev), ev)
    dist = ideal.action_distribution({"serve_side": "d", "serve_num": "1st"})
    assert dist["body"] == 0.0
    assert dist["wide"] > 0.0 and dist["t"] > 0.0


def test_ideal_mass_on_high_value_actions():
    # wide gagne 80%, t gagne 20% -> π* doit préférer wide.
    ev = _serve_events(80, 20, 20, 80)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)
    dist = ideal.action_distribution({"serve_side": "d", "serve_num": "1st"})
    assert dist["wide"] > dist["t"]


# --- limites en température -------------------------------------------------

def test_small_tau_tends_to_argmax():
    ev = _serve_events(80, 20, 20, 80)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev, tau=1e-4)
    dist = ideal.action_distribution({"serve_side": "d", "serve_num": "1st"})
    assert dist["wide"] == pytest.approx(1.0, abs=1e-3)


def test_tau_zero_is_hard_argmax():
    ev = _serve_events(80, 20, 20, 80)
    ideal = ip.build_ideal_policy(_fit_value(ev), ev, tau=0.0)
    dist = ideal.action_distribution({"serve_side": "d", "serve_num": "1st"})
    assert dist["wide"] == 1.0
    assert dist["t"] == 0.0


def test_large_tau_tends_to_uniform_on_support():
    ev = _serve_events(80, 20, 20, 80)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev, tau=1e6)
    dist = ideal.action_distribution({"serve_side": "d", "serve_num": "1st"})
    # Uniforme sur le support {wide, t} ; body reste exclu.
    assert dist["wide"] == pytest.approx(0.5, abs=1e-3)
    assert dist["t"] == pytest.approx(0.5, abs=1e-3)
    assert dist["body"] == 0.0


# --- valeur de l'idéal et contextes ---------------------------------------

def test_ideal_value_within_action_value_envelope():
    # V(π*|s) doit rester dans [min, max] des V(a|s) du support (pas de saut magique).
    ev = _serve_events(80, 20, 20, 80)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)
    v_ideal = ideal.value(model, ("d", "1st"))
    v_wide = model.value(("d", "1st"), "wide")
    v_t = model.value(("d", "1st"), "t")
    assert min(v_wide, v_t) <= v_ideal <= max(v_wide, v_t)
    # Adouci (τ fini) : n'atteint pas tout à fait le max dur.
    assert v_ideal < max(v_wide, v_t)


def test_ideal_value_hard_argmax_reaches_max():
    ev = _serve_events(80, 20, 20, 80)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev, tau=0.0)
    v_ideal = ideal.value(model, ("d", "1st"))
    assert v_ideal == pytest.approx(model.value(("d", "1st"), "wide"))


def test_unknown_context_returns_none():
    ev = _serve_events(80, 20, 20, 80)
    ideal = ip.build_ideal_policy(_fit_value(ev), ev)
    assert ideal.proba_vec(("ad", "2nd")) is None
    assert ideal.action_distribution({"serve_side": "ad", "serve_num": "2nd"}) is None
    assert ideal.value(_fit_value(ev), ("ad", "2nd")) is None


def test_build_from_precomputed_support_dict():
    # `references` accepte aussi un dict de support (pas seulement un DataFrame).
    ev = _serve_events(80, 20, 20, 80)
    model = _fit_value(ev)
    support = ip.population_support(ev, CTX, "direction", pp.SERVE_DIR_VOCAB)
    ideal = ip.build_ideal_policy(model, support)
    assert ideal.contexts() == [("d", "1st")]
    assert ideal.action_distribution({"serve_side": "d", "serve_num": "1st"})["body"] == 0.0


# --- J42 : écart au joueur idéal gap* --------------------------------------

def _player_policy(directions, population, alpha=10.0):
    """Politique π_p d'un joueur jouant `directions` dans le contexte (d, 1st)."""
    ev = pd.DataFrame(
        {"serve_side": ["d"] * len(directions), "serve_num": ["1st"] * len(directions),
         "direction": directions}
    )
    return pp.fit_policy(ev, population, alpha=alpha)


def _population(events):
    return pp.fit_population_policy(events, CTX, "direction", pp.SERVE_DIR_VOCAB, alpha=10.0)


def test_gap_non_negative():
    # gap* >= 0 partout : P ne peut pas battre l'idéal (non-circularité, §6.2).
    ev = _serve_events(80, 20, 20, 80)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)
    pop = _population(ev)
    for dirs in (["wide"] * 10, ["t"] * 10, ["wide", "t"] * 5, ["t", "t", "wide"]):
        pol = _player_policy(dirs, pop)
        assert ip.ideal_gap(pol, ideal, model, ("d", "1st")) >= -1e-12


def test_gap_zero_when_player_on_argmax():
    # π_P concentrée (alpha=0) sur l'action de plus haute V -> gap* = 0 (§6.2).
    ev = _serve_events(80, 20, 20, 80)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)
    pol = _player_policy(["wide"] * 20, _population(ev), alpha=0.0)  # dirac sur wide
    assert ip.ideal_gap(pol, ideal, model, ("d", "1st")) == pytest.approx(0.0, abs=1e-9)


def test_gap_positive_control_suboptimal_worse_than_optimal():
    # Contrôle positif : un joueur qui joue la MAUVAISE direction a un gap plus grand.
    ev = _serve_events(80, 20, 20, 80)   # wide bon (0.8), t mauvais (0.2)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)
    pop = _population(ev)
    good = _player_policy(["wide"] * 20, pop, alpha=0.0)
    bad = _player_policy(["t"] * 20, pop, alpha=0.0)
    gap_good = ip.ideal_gap(good, ideal, model, ("d", "1st"))
    gap_bad = ip.ideal_gap(bad, ideal, model, ("d", "1st"))
    assert gap_bad > gap_good
    assert gap_good == pytest.approx(0.0, abs=1e-9)


def test_gap_nan_for_unsupported_context():
    ev = _serve_events(80, 20, 20, 80)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)
    pol = _player_policy(["wide"] * 5, _population(ev))
    assert np.isnan(ip.ideal_gap(pol, ideal, model, ("ad", "2nd")))


def test_gap_contribution_reconciles_with_v1_shot_iq():
    # Réconciliation descendante (§6.4) : le gap PAR COUP redonne le Shot_IQ V1
    # quand le support de π_P coïncide avec le support de population.
    from src.models import shot_quality as sq

    ev = _serve_events(80, 20, 20, 80)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)
    pop = _population(ev)

    dirs = ["wide"] * 30 + ["t"] * 20     # joue les deux -> support {wide, t}
    player_ev = pd.DataFrame(
        {"serve_side": ["d"] * 50, "serve_num": ["1st"] * 50, "direction": dirs}
    )
    player_pol = pp.fit_policy(player_ev, pop, alpha=10.0)

    contrib = ip.gap_contributions(player_ev, ideal, model)
    v1_shot_iq = [
        sq.shot_iq_from_models(model, player_pol, ("d", "1st"), a) for a in dirs
    ]
    assert contrib["gap"].mean() == pytest.approx(float(np.mean(v1_shot_iq)), abs=1e-9)
    assert (contrib["gap"] >= -1e-12).all()


def test_aggregate_gaps_floor_and_hierarchical_fallback():
    # Repli hiérarchique + plancher réutilisés d'ADR-005 (J21).
    pop_rows = []
    for side in ("d", "ad"):
        pop_rows += [{"serve_side": side, "serve_num": "1st", "direction": "wide", "striker_won": 1.0}] * 20
        pop_rows += [{"serve_side": side, "serve_num": "1st", "direction": "wide", "striker_won": 0.0}] * 5
        pop_rows += [{"serve_side": side, "serve_num": "1st", "direction": "t", "striker_won": 0.0}] * 20
        pop_rows += [{"serve_side": side, "serve_num": "1st", "direction": "t", "striker_won": 1.0}] * 5
    ev = pd.DataFrame(pop_rows)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)

    # Décisions joueur : deuce/1st dense (40 ≥ plancher), ad/1st clairsemé (10 < plancher).
    dec_rows = (
        [{"serve_side": "d", "serve_num": "1st", "direction": "t"}] * 40
        + [{"serve_side": "ad", "serve_num": "1st", "direction": "t"}] * 10
    )
    decisions = pd.DataFrame(dec_rows)
    contrib = ip.gap_contributions(decisions, ideal, model)
    agg = ip.aggregate_gaps(contrib, context_cols=["serve_num"], split_col="serve_side", floor=30)

    dense = agg[agg["serve_side"] == "d"].iloc[0]
    sparse = agg[agg["serve_side"] == "ad"].iloc[0]
    assert dense["context_level"] == "complet" and not dense["below_floor"]
    # Cellule clairsemée (n=10) : repli sur le contexte serve_num (n_ctx=50 ≥ 30).
    assert sparse["context_level"] == "contexte" and sparse["below_floor"]
    assert (agg["gap"] >= -1e-12).all()


# --- J43 : fiche des failles absolues --------------------------------------

def test_bootstrap_gap_ci_brackets_mean():
    # L'IC encadre la moyenne et se resserre ; lo>0 pour des gaps strictement positifs.
    lo, hi = ip.bootstrap_gap_ci(np.full(200, 0.1))   # gaps constants -> IC dégénéré
    assert lo == pytest.approx(0.1) and hi == pytest.approx(0.1)
    lo2, hi2 = ip.bootstrap_gap_ci(np.array([0.0, 0.2] * 100))
    assert lo2 <= 0.1 <= hi2 and lo2 > 0.0


def test_bootstrap_gap_ci_empty():
    lo, hi = ip.bootstrap_gap_ci(np.array([]))
    assert np.isnan(lo) and np.isnan(hi)


def test_weakness_profile_sorted_and_sourced():
    # Deux contextes : dans (d,1st) le joueur joue MAL (t, faible V) -> gros gap ;
    # dans (ad,1st) il joue BIEN (wide) -> gap ~ 0. La fiche doit trier gap décroissant.
    pop_rows = []
    for side in ("d", "ad"):
        pop_rows += [{"match_id": "pop", "hitter": "Z", "serve_side": side, "serve_num": "1st", "direction": "wide", "striker_won": 1.0}] * 40
        pop_rows += [{"match_id": "pop", "hitter": "Z", "serve_side": side, "serve_num": "1st", "direction": "wide", "striker_won": 0.0}] * 10
        pop_rows += [{"match_id": "pop", "hitter": "Z", "serve_side": side, "serve_num": "1st", "direction": "t", "striker_won": 0.0}] * 40
        pop_rows += [{"match_id": "pop", "hitter": "Z", "serve_side": side, "serve_num": "1st", "direction": "t", "striker_won": 1.0}] * 10
    ev = pd.DataFrame(pop_rows)
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)

    player_rows = (
        [{"match_id": "P", "hitter": "Fed", "serve_side": "d", "serve_num": "1st", "direction": "t"}] * 40
        + [{"match_id": "P", "hitter": "Fed", "serve_side": "ad", "serve_num": "1st", "direction": "wide"}] * 40
    )
    decisions = pd.concat([ev, pd.DataFrame(player_rows)], ignore_index=True)

    fiche = ip.player_weakness_profile("Fed", decisions, ideal, model)
    assert list(fiche.columns) == ip._WEAKNESS_COLS
    # Trié par gap décroissant : la faille (d/1st, joue t) est en tête.
    assert fiche.iloc[0]["context"] == "d/1st"
    assert fiche.iloc[0]["gap"] > fiche.iloc[-1]["gap"]
    # Faille robuste (n=40 ≥ plancher, IC exclut 0) vs contexte bien joué (gap ~ 0).
    top = fiche[fiche["context"] == "d/1st"].iloc[0]
    good = fiche[fiche["context"] == "ad/1st"].iloc[0]
    assert top["robust"] and top["status"] == "robuste" and top["n"] == 40
    assert good["gap"] == pytest.approx(0.0, abs=1e-9) and not good["robust"]


def test_weakness_profile_below_floor_not_robust():
    # Un contexte sous plancher n'est jamais "robuste", même si le gap est positif.
    ev = _serve_events(80, 20, 20, 80).assign(match_id="pop", hitter="Z")
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)
    player_rows = [{"match_id": "P", "hitter": "Fed", "serve_side": "d", "serve_num": "1st", "direction": "t"}] * 5
    decisions = pd.concat([ev, pd.DataFrame(player_rows)], ignore_index=True)
    fiche = ip.player_weakness_profile("Fed", decisions, ideal, model)
    row = fiche.iloc[0]
    assert row["n"] == 5 and row["below_floor"] and not row["robust"]
    assert row["status"] == "à confirmer"


def test_weakness_profile_empty_for_unknown_player():
    ev = _serve_events(80, 20, 20, 80).assign(match_id="pop", hitter="Z")
    model = _fit_value(ev)
    ideal = ip.build_ideal_policy(model, ev)
    fiche = ip.player_weakness_profile("Nobody", ev, ideal, model)
    assert len(fiche) == 0 and list(fiche.columns) == ip._WEAKNESS_COLS
