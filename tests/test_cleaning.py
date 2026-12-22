"""Tests de parseo, limpieza y pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.cleaning import (
    MissingColumnsError,
    clean_listings,
    drop_duplicates,
    find_listings_path,
    flag_price_outliers_by_room_type,
    impute_median_by_group,
    map_superhost,
    normalize_neighbourhood_name,
    parse_price_series,
    parse_price_value,
    run_pipeline,
    safe_qcut,
    validate_required_columns,
)

ROOT = Path(__file__).resolve().parents[1]
REAL_LISTINGS = ROOT / "listings.csv.gz"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("$1,200.00", 1200.00),
        ("$1.200,00", 1200.00),
        ("1,200.50", 1200.50),
        ("1.200,50", 1200.50),
        ("$85.50", 85.50),
        ("$85,50", 85.50),
        ("$1,200", 1200.0),
        ("$1.200", 1200.0),
        ("$246.59", 246.59),
        ("$186,530.00", 186530.00),
        (1200, 1200.0),
        (1200.5, 1200.5),
        ("", np.nan),
        (None, np.nan),
        ("no-disponible", np.nan),
    ],
)
def test_parse_price_both_formats(raw, expected):
    parsed = parse_price_value(raw)
    if pd.isna(expected):
        assert pd.isna(parsed)
    else:
        assert parsed == pytest.approx(expected)


def test_parse_price_series_reports_failures():
    series = pd.Series(["$1,200.00", "$1.200,00", "", "xyz", None])
    parsed, report = parse_price_series(series)
    assert parsed.iloc[0] == pytest.approx(1200.0)
    assert parsed.iloc[1] == pytest.approx(1200.0)
    assert report["n_missing"] == 2
    assert report["n_failed"] == 1
    assert report["n_unparsed"] == 3
    assert report["n_parsed"] == 2


def test_drop_duplicates_rows_and_ids(sample_listings):
    cleaned, report = drop_duplicates(sample_listings)
    assert report["duplicados_fila"] >= 1
    assert cleaned["id"].duplicated().sum() == 0
    assert report["duplicados_removidos"] >= 1


def test_review_scores_remain_nan(sample_listings):
    result = clean_listings(sample_listings)
    completo = result.df_completo
    assert completo["review_scores_rating"].isna().any()
    assert not (completo["review_scores_rating"].fillna(-1) == 0).any()
    sin_resenas = completo.loc[~completo["tiene_resenas"], "review_scores_rating"]
    assert sin_resenas.isna().all()


def test_imputation_falls_back_to_global_median():
    df = pd.DataFrame(
        {
            "room_type": ["Entire home/apt", "Entire home/apt", "Private room", "Private room"],
            "bedrooms": [1.0, 3.0, np.nan, np.nan],
            "bathrooms": [1.0, 1.0, 1.0, 1.0],
            "accommodates": [2, 4, 2, 2],
        }
    )
    imputed, report = impute_median_by_group(df, ["bedrooms", "bathrooms", "accommodates"])
    assert imputed["bedrooms"].isna().sum() == 0
    assert imputed.loc[imputed["room_type"] == "Private room", "bedrooms"].eq(2.0).all()
    assert report["columnas"]["bedrooms"]["uso_fallback_global"] is True


def test_safe_qcut_handles_tied_edges():
    prices = pd.Series([100, 100, 100, 100, 100, 110, 110, 200])
    segments = safe_qcut(prices, q=4)
    assert segments.notna().all()
    assert set(segments.dropna().unique()).issubset(
        {"económico", "moderado", "premium", "lujo"}
    )
    assert segments.loc[prices.eq(100)].nunique() == 1
    reversed_segments = safe_qcut(prices.iloc[::-1], q=4)
    assert reversed_segments.loc[prices.eq(100)].nunique() == 1


def test_iqr_by_room_type_does_not_flag_typical_expensive_group():
    df = pd.DataFrame(
        {
            "room_type": ["Private room"] * 12 + ["Entire home/apt"] * 12,
            "price": [50, 52, 48, 51, 49, 53, 50, 47, 54, 50, 52, 400]
            + [300, 310, 290, 305, 295, 308, 302, 299, 301, 307, 304, 900],
        }
    )
    flags, report = flag_price_outliers_by_room_type(df, min_group_size=8)
    # 300 es típico para departamento entero y no debería marcarse por el IQR global
    entire_typical = df["room_type"].eq("Entire home/apt") & df["price"].eq(300)
    assert not flags.loc[entire_typical].any()
    assert flags.loc[df["price"].eq(400)].all()
    assert flags.loc[df["price"].eq(900)].all()
    assert report["n_outliers"] >= 2


def test_iqr_small_group_falls_back_to_global():
    df = pd.DataFrame(
        {
            "room_type": ["Private room"] * 10 + ["Hotel room"] * 2,
            "price": [50] * 9 + [400] + [80, 90],
        }
    )
    _, report = flag_price_outliers_by_room_type(df, min_group_size=8)
    assert "Hotel room" in report["fallback_global"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  palermo ", "Palermo"),
        ("VILLA DEL PARQUE", "Villa del Parque"),
        ("la boca", "La Boca"),
        ("san nicolas", "San Nicolas"),
        ("Villa O'Higgins", "Villa O'Higgins"),
        ("villa o'higgins", "Villa O'Higgins"),
        ("PARQUE DE LOS PATRICIOS", "Parque de los Patricios"),
    ],
)
def test_normalize_neighbourhood_name(raw, expected):
    assert normalize_neighbourhood_name(raw) == expected


def test_validate_required_columns_raises():
    df = pd.DataFrame({"id": [1], "price": ["$10.00"]})
    with pytest.raises(MissingColumnsError, match="Faltan columnas críticas"):
        validate_required_columns(df)


def test_map_superhost_reports_unrecognized():
    series = pd.Series(["t", "f", None, "maybe"])
    mapped, report = map_superhost(series)
    assert bool(mapped.iloc[0]) is True
    assert bool(mapped.iloc[1]) is False
    assert pd.isna(mapped.iloc[2])
    assert pd.isna(mapped.iloc[3])
    assert "maybe" in report["valores_no_reconocidos"]
    assert report["n_no_reconocidos"] == 1


def test_map_superhost_accepts_numeric_flags_with_nulls():
    series = pd.Series([1.0, 0.0, np.nan, 1, 0])
    mapped, report = map_superhost(series)
    assert bool(mapped.iloc[0]) is True
    assert bool(mapped.iloc[1]) is False
    assert pd.isna(mapped.iloc[2])
    assert bool(mapped.iloc[3]) is True
    assert bool(mapped.iloc[4]) is False
    assert report["valores_no_reconocidos"] == []


def test_blank_neighbourhoods_are_dropped(sample_listings):
    df = sample_listings.copy()
    blank = df.iloc[[0]].copy()
    blank["id"] = 999
    blank["neighbourhood_cleansed"] = "   "
    blank["price"] = "$150.00"
    df = pd.concat([df, blank], ignore_index=True)
    result = clean_listings(df)
    assert 999 not in set(result.df_completo["id"])
    assert result.df_completo["neighbourhood_cleansed"].isna().sum() == 0


def test_pipeline_on_synthetic_fixture(sample_listings):
    result = clean_listings(sample_listings)
    assert result.report["price"]["n_failed"] >= 1
    assert result.df_completo["id"].duplicated().sum() == 0
    assert "Villa del Parque" in set(result.df_completo["neighbourhood_cleansed"])
    assert result.df_completo["review_scores_rating"].isna().any()
    barrios = result.report["barrios"]
    assert barrios["barrios_unicos_antes"] >= barrios["barrios_unicos_despues"]
    assert len(result.df_clean) <= len(result.df_completo)
    assert "maybe" in result.report["host_is_superhost"]["valores_no_reconocidos"]
    unrecognized = result.df_completo.loc[
        result.df_completo["id"].eq(7), "host_is_superhost"
    ]
    assert unrecognized.isna().all()


def test_find_listings_path_looks_in_cwd_and_raw(tmp_path, monkeypatch):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    target = raw_dir / "listings.csv.gz"
    target.write_bytes(b"dummy")
    monkeypatch.chdir(tmp_path)
    found = find_listings_path(tmp_path)
    assert found == target.resolve()


def test_run_pipeline_uses_root_for_input_discovery(tmp_path, monkeypatch):
    project = tmp_path / "project"
    other = tmp_path / "other"
    project.mkdir()
    other.mkdir()
    (project / "src").mkdir()
    (project / "src" / "cleaning.py").write_text("# marker\n", encoding="utf-8")
    raw_dir = project / "data" / "raw"
    raw_dir.mkdir(parents=True)
    sample = pd.DataFrame(
        {
            "id": [1],
            "name": ["Depto"],
            "neighbourhood_cleansed": ["Palermo"],
            "room_type": ["Entire home/apt"],
            "price": ["$100.00"],
            "minimum_nights": [1],
            "maximum_nights": [10],
            "number_of_reviews": [2],
            "review_scores_rating": [4.5],
            "availability_365": [20],
            "host_is_superhost": ["t"],
            "accommodates": [2],
            "bedrooms": [1],
            "bathrooms": [1.0],
        }
    )
    listings = raw_dir / "listings.csv.gz"
    sample.to_csv(listings, index=False, compression="gzip")
    monkeypatch.chdir(other)
    result = run_pipeline(root=project, export=False)
    assert result.listings_path == listings.resolve()
    assert result.report["filas_originales"] == 1


@pytest.mark.skipif(not REAL_LISTINGS.exists(), reason="listings.csv.gz no está en el repo")
def test_real_listings_price_column_and_pipeline(tmp_path):
    df = pd.read_csv(REAL_LISTINGS, low_memory=False)
    validate_required_columns(df)
    parsed, report = parse_price_series(df["price"])
    assert report["n_unparsed"] == int(parsed.isna().sum())
    # El snapshot commiteado (Albany 2026-02-15) tiene price vacío
    assert report["n_parsed"] == 0
    assert report["n_missing"] == len(df)

    result = run_pipeline(listings_path=REAL_LISTINGS, root=ROOT, export=False)
    assert result.report["filas_originales"] == len(df)
    assert result.report["filas_completo"] == 0
    assert result.df_completo.empty
