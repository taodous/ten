"""Tests du rapport deux-étapes (`src/matchup/report_v2.py`, J46).

Vérifie : la sous-section « Failles absolues de Y » en amont (Bloc 1), la double
justification (`gap*` + force de X) dans les blocs de confrontation, la structure
constats robustes / tendances à confirmer, et le message d'absence d'opportunité.
Réutilise le monde synthétique cohérent de `test_engine_v2`.
"""

from src.matchup import report_v2
from tests.test_engine_v2 import _pm, _two_stage_world


def test_ctx_serve_fr():
    assert report_v2._ctx_serve_fr("deuce/2nd") == "côté deuce (2e service)"
    assert report_v2._ctx_serve_fr("ad/1st") == "côté avantage (1er service)"


def test_absolute_weaknesses_sourced_and_labelled():
    x, y, ideal_refs, references = _two_stage_world()
    m = report_v2.e2.confront_two_stage(x, y, ideal_refs, references)
    section = report_v2.render_absolute_weaknesses(m.fail_y, m.player_y)
    assert "Failles absolues de Yy" in section
    assert "côté deuce (2e service)" in section     # contexte traduit
    assert "vs le joueur idéal" in section and "n=" in section
    assert "robuste" in section                     # statut affiché


def test_full_report_reads_two_stage():
    x, y, ideal_refs, references = _two_stage_world()
    txt = report_v2.generate_report_v2(x, y, ideal_refs, references,
                                       min_serve=20, min_return=20, min_freq=0.15)
    # Structure complète et en-tête deux-étapes.
    for marker in ("Rapport pré-match (deux étapes)", "Bloc 1", "Bloc 2", "Bloc 3"):
        assert marker in txt
    # La faille absolue de Y est lue AVANT le Bloc 2.
    assert txt.index("Failles absolues de Yy") < txt.index("Bloc 2")
    # Double justification dans la confrontation : gap* (décision) ET edge (force).
    assert "décide sous l'optimal" in txt and "vs le joueur idéal" in txt
    assert "avantage net" in txt and "pts" in txt


def test_report_has_robust_or_tentative_grouping():
    x, y, ideal_refs, references = _two_stage_world()
    txt = report_v2.generate_report_v2(x, y, ideal_refs, references,
                                       min_serve=20, min_return=20, min_freq=0.15)
    assert ("Constats robustes" in txt) or ("Tendances à confirmer" in txt)


def test_no_opportunity_message_when_flat():
    # Retours plats (= population) -> aucun edge -> aucune zone à deux temps,
    # même si Y a des failles absolues (le diagnostic reste, la confrontation non).
    _, _, ideal_refs, references = _two_stage_world()
    pop = {"body": (0.40, 1000), "wide": (0.40, 1000)}
    flat_x = _pm("Xx", {"body": (0.5, 60), "wide": (0.5, 60)},
                 {"body": (0.40, 100), "wide": (0.40, 100)}, pop)
    flat_y = _pm("Yy", {"body": (0.5, 60), "wide": (0.5, 60)},
                 {"body": (0.40, 100), "wide": (0.40, 100)}, pop)
    txt = report_v2.generate_report_v2(flat_x, flat_y, ideal_refs, references,
                                       min_serve=20, min_return=20, min_freq=0.15)
    assert "Aucune situation nette" in txt
