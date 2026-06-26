"""Tests du chargement des données MCP (`src/data/loader.py`).

Les tests de résolution de fichiers et de typage tournent sur des CSV factices
(tmp_path) pour rester rapides et indépendants du clone MCP réel. Un test
d'intégration léger valide le chargement réel s'il est disponible.
"""

import pandas as pd
import pytest

from src.data import loader


def _write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def test_resolve_prefers_consolidated_file(tmp_path):
    (tmp_path / "charting-m-points.csv").write_text("x")
    (tmp_path / "charting-m-points-2010s.csv").write_text("x")
    files = loader._resolve_point_files("m", tmp_path)
    assert [f.name for f in files] == ["charting-m-points.csv"]


def test_resolve_falls_back_to_decade_parts(tmp_path):
    (tmp_path / "charting-m-points-to-2009.csv").write_text("x")
    (tmp_path / "charting-m-points-2020s.csv").write_text("x")
    files = loader._resolve_point_files("m", tmp_path)
    names = [f.name for f in files]
    assert "charting-m-points-to-2009.csv" in names
    assert "charting-m-points-2020s.csv" in names


def test_resolve_raises_when_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        loader._resolve_point_files("m", tmp_path)


def test_load_points_concatenates_and_types(tmp_path):
    _write_csv(
        tmp_path / "charting-m-points-to-2009.csv",
        [{"match_id": "m1", "Pt": 1, "Svr": 1, "PtWinner": 1, "1st": "6*", "2nd": ""}],
    )
    _write_csv(
        tmp_path / "charting-m-points-2010s.csv",
        [{"match_id": "m2", "Pt": 1, "Svr": 2, "PtWinner": 2, "1st": "4n", "2nd": "6w"}],
    )
    df = loader.load_points("m", raw_dir=tmp_path)
    assert len(df) == 2
    # Séquences garanties non nulles et manipulables comme du texte.
    assert df["2nd"].isna().sum() == 0
    assert all(isinstance(v, str) for v in df["1st"])
    # Colonnes de score typées entier nullable.
    assert str(df["Svr"].dtype) == "Int64"


def test_load_points_fills_missing_sequences(tmp_path):
    _write_csv(
        tmp_path / "charting-m-points.csv",
        [{"match_id": "m1", "Pt": 1, "Svr": 1, "1st": "6*", "2nd": None}],
    )
    df = loader.load_points("m", raw_dir=tmp_path)
    assert df.loc[0, "2nd"] == ""


def test_load_matches_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        loader.load_matches("m", raw_dir=tmp_path)


@pytest.mark.skipif(
    not (loader.RAW_DIR.exists() and any(loader.RAW_DIR.glob("charting-m-points*.csv"))),
    reason="données MCP réelles non clonées",
)
def test_integration_real_points_load():
    df = loader.load_points("m")
    # Schéma brut attendu : colonnes clés présentes, volume conséquent.
    for col in ("match_id", "Pt", "Svr", "1st", "2nd", "PtWinner"):
        assert col in df.columns
    assert len(df) > 100_000
