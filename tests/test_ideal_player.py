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
