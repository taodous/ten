"""Test placeholder — vérifie que l'environnement de test et les imports marchent.

Sera remplacé par de vrais tests à mesure que les modules sont implémentés
(J1+). Sert pour l'instant à valider que `pytest` tourne et que le package `src`
est importable.
"""


def test_package_importable():
    """Le package `src` et ses sous-modules s'importent sans erreur."""
    import src  # noqa: F401
    import src.data  # noqa: F401
    import src.models  # noqa: F401
    import src.matchup  # noqa: F401
    import src.viz  # noqa: F401


def test_placeholder_truth():
    """Sanity check trivial — l'environnement de test est opérationnel."""
    assert True
