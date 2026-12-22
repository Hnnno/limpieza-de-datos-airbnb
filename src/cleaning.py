"""Limpieza reproducible de listings de Airbnb.

El notebook ``airbnb_01_cleaning.ipynb`` importa este módulo y ejecuta el
pipeline. Las funciones públicas también se usan en la suite de tests.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "id",
    "name",
    "neighbourhood_cleansed",
    "room_type",
    "price",
    "minimum_nights",
    "maximum_nights",
    "number_of_reviews",
    "review_scores_rating",
    "availability_365",
    "host_is_superhost",
    "accommodates",
    "bedrooms",
    "bathrooms",
]

WORKING_COLUMNS = list(REQUIRED_COLUMNS)

IMPUTE_COLUMNS = ["bedrooms", "bathrooms", "accommodates"]

PRICE_SEGMENT_LABELS = ["económico", "moderado", "premium", "lujo"]

SPANISH_PARTICLES = {"de", "del", "la", "las", "los"}

SUPERHOST_TRUE = {"t", "true", "1", "1.0", "yes", "y", "si", "sí"}
SUPERHOST_FALSE = {"f", "false", "0", "0.0", "no", "n"}

CURRENCY_RE = re.compile(r"[^\d,.\-]")
IQR_MIN_GROUP_SIZE = 8


class MissingColumnsError(ValueError):
    """Faltan columnas críticas en el dataset de entrada."""


@dataclass
class CleaningResult:
    """Resultado del pipeline de limpieza."""

    df_raw: pd.DataFrame
    df_completo: pd.DataFrame
    df_clean: pd.DataFrame
    report: dict[str, Any] = field(default_factory=dict)
    listings_path: Path | None = None
    completo_path: Path | None = None
    clean_path: Path | None = None


def find_project_root(start: Path | str | None = None) -> Path:
    """Localiza la raíz del proyecto a partir del directorio actual."""
    start_path = Path(start).resolve() if start is not None else Path.cwd().resolve()
    for candidate in [start_path, *start_path.parents]:
        markers = [
            candidate / "listings.csv.gz",
            candidate / "data" / "raw" / "listings.csv.gz",
            candidate / "src" / "cleaning.py",
            candidate / "airbnb_01_cleaning.ipynb",
        ]
        if any(marker.exists() for marker in markers):
            return candidate
    return start_path


def find_listings_path(start: Path | str | None = None) -> Path:
    """Busca ``listings.csv.gz`` en la carpeta actual, la raíz o ``data/raw/``."""
    start_path = Path(start).resolve() if start is not None else Path.cwd().resolve()
    root = find_project_root(start_path)
    candidates = [
        start_path / "data" / "raw" / "listings.csv.gz",
        root / "data" / "raw" / "listings.csv.gz",
        start_path / "listings.csv.gz",
        root / "listings.csv.gz",
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved
    searched = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        "No se encontró listings.csv.gz. Colocá el archivo en la carpeta "
        "actual o en data/raw/.\nRutas revisadas:\n"
        f"{searched}"
    )


def ensure_output_dirs(root: Path | str | None = None) -> tuple[Path, Path]:
    """Crea ``data/clean/`` e ``img/`` si no existen."""
    project_root = find_project_root(root)
    clean_dir = project_root / "data" / "clean"
    img_dir = project_root / "img"
    clean_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    (project_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    return clean_dir, img_dir


def validate_required_columns(
    df: pd.DataFrame,
    required: list[str] | None = None,
) -> None:
    """Lanza un error claro si falta alguna columna crítica."""
    required = required or REQUIRED_COLUMNS
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise MissingColumnsError(
            "Faltan columnas críticas en el dataset: "
            + ", ".join(missing)
            + ". Columnas disponibles: "
            + ", ".join(map(str, df.columns))
        )


def _is_missing_price(value: Any) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return True
    if pd.isna(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _normalize_numeric_string(raw: str) -> str | None:
    """Convierte un precio textual anglosajón o latino a un literal float."""
    text = raw.strip()
    if not text:
        return None

    negative = text.startswith("-") or text.startswith("(")
    cleaned = CURRENCY_RE.sub("", text)
    if cleaned in {"", "-", ".", ",", "-.", "-,"}:
        return None

    if cleaned.startswith("-"):
        cleaned = cleaned[1:]
        negative = True

    has_comma = "," in cleaned
    has_dot = "." in cleaned

    if has_comma and has_dot:
        if cleaned.rfind(",") > cleaned.rfind("."):
            # Formato latino/europeo: 1.200,00
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            # Formato anglosajón: 1,200.00
            cleaned = cleaned.replace(",", "")
    elif has_comma:
        parts = cleaned.split(",")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[-1]) == 3):
            cleaned = cleaned.replace(",", "")
        else:
            cleaned = cleaned.replace(",", ".")
    elif has_dot:
        parts = cleaned.split(".")
        if len(parts) > 2:
            cleaned = cleaned.replace(".", "")
        elif len(parts) == 2 and len(parts[-1]) == 3 and 1 <= len(parts[0]) <= 3:
            # 1.200 → miles latinos; 85.00 queda como decimal porque tiene 2 dígitos
            cleaned = cleaned.replace(".", "")

    if negative:
        cleaned = f"-{cleaned}"
    return cleaned


def parse_price_value(value: Any) -> float:
    """Parsea un precio individual. Devuelve ``np.nan`` si no es convertible."""
    if _is_missing_price(value):
        return np.nan
    if isinstance(value, (int, np.integer)):
        return float(value)
    if isinstance(value, (float, np.floating)):
        return float(value)

    normalized = _normalize_numeric_string(str(value))
    if normalized is None:
        return np.nan
    parsed = pd.to_numeric(pd.Series([normalized]), errors="coerce").iloc[0]
    return float(parsed) if pd.notna(parsed) else np.nan


def parse_price_series(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Parsea la serie ``price`` y reporta faltantes y fallos de parseo."""
    parsed = series.map(parse_price_value)
    parsed = pd.to_numeric(parsed, errors="coerce")

    missing_mask = series.map(_is_missing_price)
    failed_mask = parsed.isna() & ~missing_mask
    report = {
        "n_missing": int(missing_mask.sum()),
        "n_failed": int(failed_mask.sum()),
        "n_unparsed": int(parsed.isna().sum()),
        "n_parsed": int(parsed.notna().sum()),
    }
    return parsed, report


def _capitalize_token(token: str) -> str:
    """Capitaliza un token sin romper apóstrofos (O'Higgins, D'Atri)."""
    if not token:
        return token
    chars = list(token.lower())
    chars[0] = chars[0].upper()
    for index, char in enumerate(chars[:-1]):
        if char in {"'", "’"} and chars[index + 1].isalpha():
            chars[index + 1] = chars[index + 1].upper()
    return "".join(chars)


def normalize_neighbourhood_name(value: Any) -> Any:
    """Normaliza un barrio: strip, espacios y capitalización con partículas."""
    if _is_missing_price(value):
        return np.nan
    text = re.sub(r"\s+", " ", str(value).strip())
    if not text:
        return np.nan

    words = text.split(" ")
    normalized: list[str] = []
    for index, word in enumerate(words):
        lower = word.lower()
        if index > 0 and lower in SPANISH_PARTICLES:
            normalized.append(lower)
        else:
            normalized.append(_capitalize_token(word))
    return " ".join(normalized)


def normalize_neighbourhoods(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Normaliza barrios y reporta únicos antes/después."""
    before = int(series.nunique(dropna=True))
    normalized = series.map(normalize_neighbourhood_name)
    after = int(normalized.nunique(dropna=True))
    report = {
        "barrios_unicos_antes": before,
        "barrios_unicos_despues": after,
    }
    return normalized, report


def _superhost_key(value: Any) -> str | None:
    """Normaliza un flag de superhost, incluyendo 1/0 y 1.0/0.0."""
    if pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return "t" if bool(value) else "f"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if float(value).is_integer():
            return str(int(value))
        return str(value).strip().lower()
    return str(value).strip().lower()


def map_superhost(series: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    """Mapea ``host_is_superhost`` y reporta valores no reconocidos."""
    unique_values = [value for value in series.dropna().unique().tolist()]
    unrecognized: list[Any] = []

    def _map_one(value: Any) -> Any:
        key = _superhost_key(value)
        if key is None:
            return pd.NA
        if key in SUPERHOST_TRUE:
            return True
        if key in SUPERHOST_FALSE:
            return False
        return pd.NA

    mapped = series.map(_map_one)
    for value in unique_values:
        key = _superhost_key(value)
        if key not in SUPERHOST_TRUE and key not in SUPERHOST_FALSE:
            unrecognized.append(value)

    unrecognized_mask = mapped.isna() & series.notna()
    report = {
        "valores_unicos": unique_values,
        "valores_no_reconocidos": unrecognized,
        "n_no_reconocidos": int(unrecognized_mask.sum()),
    }
    return mapped.astype("boolean"), report


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Elimina filas duplicadas y duplicados por ``id``."""
    n_full = int(df.duplicated().sum())
    without_full = df.drop_duplicates().copy()
    n_id = int(without_full.duplicated(subset=["id"]).sum()) if "id" in without_full.columns else 0
    if "id" in without_full.columns:
        without_id = without_full.drop_duplicates(subset=["id"], keep="first").copy()
    else:
        without_id = without_full
    report = {
        "duplicados_fila": n_full,
        "duplicados_id": n_id,
        "duplicados_removidos": n_full + n_id,
        "filas_despues": int(len(without_id)),
    }
    return without_id, report


def impute_median_by_group(
    df: pd.DataFrame,
    columns: list[str],
    group_col: str = "room_type",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Imputa por mediana de grupo y usa la mediana global como fallback."""
    result = df.copy()
    report: dict[str, Any] = {"columnas": {}}

    for column in columns:
        if column not in result.columns:
            continue
        series = pd.to_numeric(result[column], errors="coerce")
        n_missing_before = int(series.isna().sum())
        group_median = series.groupby(result[group_col]).transform("median")
        filled = series.fillna(group_median)
        global_median = series.median()
        used_global = bool(filled.isna().any() and pd.notna(global_median))
        if pd.notna(global_median):
            filled = filled.fillna(global_median)
        result[column] = filled
        report["columnas"][column] = {
            "nulos_antes": n_missing_before,
            "nulos_despues": int(result[column].isna().sum()),
            "uso_fallback_global": used_global,
            "mediana_global": None if pd.isna(global_median) else float(global_median),
        }
    return result, report


def safe_qcut(
    series: pd.Series,
    q: int = 4,
    labels: list[str] | None = None,
) -> pd.Series:
    """Corta en cuantiles aunque haya empates en los bordes."""
    labels = labels or PRICE_SEGMENT_LABELS
    numeric = pd.to_numeric(series, errors="coerce")
    result = pd.Series(pd.NA, index=series.index, dtype="object")
    valid = numeric.dropna()
    if valid.empty:
        return result

    n_valid = int(valid.shape[0])
    n_unique = int(valid.nunique())
    if n_valid < 1:
        return result
    if n_unique <= 1 or min(q, n_valid) <= 1:
        result.loc[valid.index] = labels[0]
        return result

    n_bins = min(q, n_valid)
    try:
        cut = pd.qcut(valid, q=n_bins, duplicates="drop")
    except ValueError:
        cut = pd.qcut(valid.rank(method="average"), q=n_bins, duplicates="drop")

    categories = list(cut.cat.categories)
    rename = {
        category: labels[index] if index < len(labels) else f"segmento_{index + 1}"
        for index, category in enumerate(categories)
    }
    labeled = cut.cat.rename_categories(rename)
    result.loc[labeled.index] = labeled.astype("object")
    return result


def iqr_bounds(series: pd.Series) -> tuple[float, float, float, float, float]:
    """Devuelve Q1, Q3, IQR y límites inferior/superior."""
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = max(0.0, q1 - 1.5 * iqr)
    upper = q3 + 1.5 * iqr
    return q1, q3, iqr, lower, upper


def flag_price_outliers_by_room_type(
    df: pd.DataFrame,
    price_col: str = "price",
    group_col: str = "room_type",
    min_group_size: int = IQR_MIN_GROUP_SIZE,
) -> tuple[pd.Series, dict[str, Any]]:
    """Marca outliers de precio con IQR por ``room_type`` y fallback global."""
    flags = pd.Series(False, index=df.index)
    report: dict[str, Any] = {"grupos": {}, "fallback_global": []}

    if df.empty or price_col not in df.columns:
        report["n_outliers"] = 0
        return flags, report

    prices = pd.to_numeric(df[price_col], errors="coerce")
    valid_prices = prices.dropna()
    if valid_prices.empty:
        report["n_outliers"] = 0
        return flags, report

    _, _, _, global_lower, global_upper = iqr_bounds(valid_prices)
    report["limites_globales"] = {"inferior": global_lower, "superior": global_upper}

    for room_type, group in df.groupby(group_col, dropna=False):
        group_prices = pd.to_numeric(group[price_col], errors="coerce").dropna()
        use_global = len(group_prices) < min_group_size
        if not use_global:
            _, _, iqr, lower, upper = iqr_bounds(group_prices)
            if iqr == 0:
                use_global = True
        if use_global:
            lower, upper = global_lower, global_upper
            report["fallback_global"].append(str(room_type))
        group_flags = (group_prices < lower) | (group_prices > upper)
        flags.loc[group_flags.index] = group_flags
        report["grupos"][str(room_type)] = {
            "n": int(len(group_prices)),
            "limite_inf": float(lower),
            "limite_sup": float(upper),
            "outliers": int(group_flags.sum()),
            "fallback_global": use_global,
        }

    report["n_outliers"] = int(flags.sum())
    return flags, report


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega columnas derivadas usadas en el análisis posterior."""
    result = df.copy()
    if result.empty:
        result["es_dpto_completo"] = pd.Series(dtype="boolean")
        result["tiene_resenas"] = pd.Series(dtype="boolean")
        result["segmento_precio"] = pd.Series(dtype="object")
        return result

    result["es_dpto_completo"] = result["room_type"].eq("Entire home/apt")
    reviews = pd.to_numeric(result["number_of_reviews"], errors="coerce").fillna(0)
    result["tiene_resenas"] = reviews.gt(0)
    result["segmento_precio"] = safe_qcut(result["price"], q=4, labels=PRICE_SEGMENT_LABELS)
    return result


def select_working_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Selecciona las columnas de trabajo, conservando ``bathrooms_text`` si existe."""
    columns = [column for column in WORKING_COLUMNS if column in df.columns]
    if "bathrooms_text" in df.columns and "bathrooms_text" not in columns:
        columns.append("bathrooms_text")
    return df.loc[:, columns].copy()


def fill_bathrooms_from_text(df: pd.DataFrame) -> pd.DataFrame:
    """Completa ``bathrooms`` desde ``bathrooms_text`` cuando el número falta."""
    result = df.copy()
    if "bathrooms" not in result.columns or "bathrooms_text" not in result.columns:
        return result

    bathrooms = pd.to_numeric(result["bathrooms"], errors="coerce")
    extracted = (
        result["bathrooms_text"]
        .astype("string")
        .str.extract(r"(\d+(?:[.,]\d+)?)", expand=False)
        .str.replace(",", ".", regex=False)
    )
    extracted_num = pd.to_numeric(extracted, errors="coerce")
    half_bath = result["bathrooms_text"].astype("string").str.contains(
        r"half-bath|medio baño",
        case=False,
        na=False,
    )
    extracted_num = extracted_num.mask(extracted_num.isna() & half_bath, 0.5)
    result["bathrooms"] = bathrooms.fillna(extracted_num)
    return result


def coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas numéricas con coerción controlada."""
    result = df.copy()
    numeric_cols = [
        "minimum_nights",
        "maximum_nights",
        "number_of_reviews",
        "review_scores_rating",
        "availability_365",
        "accommodates",
        "bedrooms",
        "bathrooms",
    ]
    for column in numeric_cols:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in ["minimum_nights", "maximum_nights", "number_of_reviews", "availability_365"]:
        if column in result.columns:
            result[column] = result[column].astype("Int64")
    return result


def load_raw_listings(
    path: Path | str | None = None,
    start: Path | str | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Carga el CSV comprimido desde la ruta dada o la búsqueda estándar."""
    listings_path = Path(path) if path is not None else find_listings_path(start)
    df_raw = pd.read_csv(listings_path, low_memory=False)
    return df_raw, listings_path


def clean_listings(df_raw: pd.DataFrame) -> CleaningResult:
    """Ejecuta la limpieza sobre un DataFrame ya cargado."""
    validate_required_columns(df_raw)
    report: dict[str, Any] = {
        "filas_originales": int(len(df_raw)),
        "columnas_originales": int(df_raw.shape[1]),
    }

    df = select_working_columns(df_raw)
    df, dup_report = drop_duplicates(df)
    report["duplicados"] = dup_report

    parsed_price, price_report = parse_price_series(df["price"])
    df = df.copy()
    df["price"] = parsed_price
    report["price"] = price_report

    df = coerce_numeric_columns(df)
    df = fill_bathrooms_from_text(df)

    superhost_original_missing = df["host_is_superhost"].isna()
    superhost, superhost_report = map_superhost(df["host_is_superhost"])
    df["host_is_superhost"] = superhost
    report["host_is_superhost"] = superhost_report

    n_before_filters = len(df)
    df = df.dropna(subset=["price"]).copy()
    df = df.loc[df["price"] > 0].copy()

    # Normalizar antes de filtrar barrios: un nombre en blanco no es nulo
    # hasta pasar por normalize_neighbourhood_name.
    neighbourhoods, barrio_report = normalize_neighbourhoods(df["neighbourhood_cleansed"])
    df["neighbourhood_cleansed"] = neighbourhoods
    report["barrios"] = barrio_report
    df = df.dropna(subset=["neighbourhood_cleansed"]).copy()
    report["filas_sin_precio_o_barrio"] = int(n_before_filters - len(df))

    # review_scores_rating se deja como NaN: nulo ≠ puntuación 0
    # Solo los nulos originales de superhost pasan a False; los valores
    # no reconocidos se conservan como NA y quedan reportados.
    fill_superhost = superhost_original_missing.reindex(df.index).fillna(False)
    df.loc[fill_superhost, "host_is_superhost"] = False

    df, impute_report = impute_median_by_group(df, IMPUTE_COLUMNS, group_col="room_type")
    report["imputacion"] = impute_report

    unexpected_nulls = {
        column: int(df[column].isna().sum())
        for column in IMPUTE_COLUMNS
        if column in df.columns and df[column].isna().any()
    }
    report["nulos_inesperados_imputacion"] = unexpected_nulls

    outlier_flags, outlier_report = flag_price_outliers_by_room_type(df)
    report["outliers"] = outlier_report

    df_completo = add_derived_columns(df)
    df_clean = add_derived_columns(df.loc[~outlier_flags].copy())

    report["filas_completo"] = int(len(df_completo))
    report["filas_clean"] = int(len(df_clean))
    report["nulos_completo"] = int(df_completo.isna().sum().sum()) if not df_completo.empty else 0
    report["nulos_clean"] = int(df_clean.isna().sum().sum()) if not df_clean.empty else 0
    report["review_scores_rating_nulos_completo"] = (
        int(df_completo["review_scores_rating"].isna().sum()) if not df_completo.empty else 0
    )
    if not df_completo.empty:
        report["precio_mediano_completo"] = float(df_completo["price"].median())
        report["precio_promedio_completo"] = float(df_completo["price"].mean())
    else:
        report["precio_mediano_completo"] = None
        report["precio_promedio_completo"] = None
    if not df_clean.empty:
        report["precio_mediano_clean"] = float(df_clean["price"].median())
        report["precio_promedio_clean"] = float(df_clean["price"].mean())
        report["barrios_unicos_clean"] = int(df_clean["neighbourhood_cleansed"].nunique())
    else:
        report["precio_mediano_clean"] = None
        report["precio_promedio_clean"] = None
        report["barrios_unicos_clean"] = 0

    return CleaningResult(
        df_raw=df_raw,
        df_completo=df_completo,
        df_clean=df_clean,
        report=report,
    )


def export_datasets(
    result: CleaningResult,
    root: Path | str | None = None,
) -> CleaningResult:
    """Exporta el dataset completo y el filtrado sin outliers."""
    clean_dir, _ = ensure_output_dirs(root)
    completo_path = clean_dir / "airbnb_buenosaires_completo.csv"
    clean_path = clean_dir / "airbnb_buenosaires_clean.csv"
    result.df_completo.to_csv(completo_path, index=False)
    result.df_clean.to_csv(clean_path, index=False)
    result.completo_path = completo_path
    result.clean_path = clean_path
    return result


def run_pipeline(
    listings_path: Path | str | None = None,
    root: Path | str | None = None,
    export: bool = True,
) -> CleaningResult:
    """Carga, limpia y opcionalmente exporta ambos datasets."""
    project_root = find_project_root(root)
    ensure_output_dirs(project_root)
    df_raw, resolved_path = load_raw_listings(listings_path, start=project_root)
    result = clean_listings(df_raw)
    result.listings_path = resolved_path
    if export:
        export_datasets(result, root=project_root)
    return result


def format_report(report: dict[str, Any]) -> str:
    """Arma un resumen textual del reporte de limpieza."""
    price = report.get("price", {})
    dups = report.get("duplicados", {})
    barrios = report.get("barrios", {})
    outliers = report.get("outliers", {})
    superhost = report.get("host_is_superhost", {})
    lines = [
        "=" * 52,
        "       REPORTE DE LIMPIEZA DE DATOS",
        "=" * 52,
        f"  Dataset original:          {report.get('filas_originales', 0):>8,} filas · "
        f"{report.get('columnas_originales', 0)} cols",
        f"  Precios parseados:         {price.get('n_parsed', 0):>8,}",
        f"  Precios faltantes:         {price.get('n_missing', 0):>8,}",
        f"  Precios no parseables:     {price.get('n_failed', 0):>8,}",
        f"  Duplicados removidos:      {dups.get('duplicados_removidos', 0):>8,}",
        f"  Dataset completo:          {report.get('filas_completo', 0):>8,} filas",
        f"  Dataset sin outliers:      {report.get('filas_clean', 0):>8,} filas",
        f"  Outliers de precio:        {outliers.get('n_outliers', 0):>8,}",
        f"  Barrios únicos antes:      {barrios.get('barrios_unicos_antes', 0):>8,}",
        f"  Barrios únicos después:    {barrios.get('barrios_unicos_despues', 0):>8,}",
        f"  Superhost no reconocidos:  {len(superhost.get('valores_no_reconocidos', [])):>8,}",
        "=" * 52,
    ]
    return "\n".join(lines)


def main() -> None:
    result = run_pipeline()
    print(f"Archivo de entrada: {result.listings_path}")
    print(format_report(result.report))
    if result.report.get("price", {}).get("n_parsed", 0) == 0:
        print(
            "\nAdvertencia: no quedó ningún precio parseable. "
            "El snapshot actual de listings.csv.gz tiene la columna price vacía."
        )
    if result.completo_path:
        print(f"\nExportado: {result.completo_path}")
    if result.clean_path:
        print(f"Exportado: {result.clean_path}")


if __name__ == "__main__":
    main()
