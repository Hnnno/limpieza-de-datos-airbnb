# Limpieza de datos de Airbnb

Proyecto de limpieza de datos reales de Inside Airbnb. El notebook `airbnb_01_cleaning.ipynb` importa la lógica de `src/cleaning.py`, documenta cada decisión y exporta dos datasets listos para análisis.

Este repositorio **no incluye validación SQL**. El flujo es Python + pandas.

---

## Dataset incluido en el repo

- **Fuente:** [Inside Airbnb](http://insideairbnb.com/get-the-data/)
- **Archivo commiteado:** `listings.csv.gz` en la raíz del repositorio
- **Snapshot real del archivo:** Albany, NY — `last_scraped = 2026-02-15`
- **Tamaño:** 453 filas × 85 columnas
- **Barrios del snapshot:** 15 wards (`THIRD WARD`, `SIXTH WARD`, …)
- **`price`:** 453/453 valores vacíos. En este corte Inside Airbnb publicó la columna sin precios, un problema conocido de varios scrapes 2025–2026.

El notebook y los CSV de salida conservan el prefijo `airbnb_buenosaires_` porque el análisis previsto es CABA. Para trabajar con Buenos Aires, descargá el `listings.csv.gz` de esa ciudad y colocalo en `data/raw/`. El pipeline busca primero `data/raw/listings.csv.gz` y, si no está, usa el archivo de la raíz.

En el corte de Buenos Aires del 23 de septiembre de 2026, `price` viene en formato anglosajón, por ejemplo `"$186,530.00"`. El parser también acepta formato latino/europeo (`"$1.200,00"`).

---

## Estructura del proyecto

```
limpieza-de-datos-airbnb/
├── airbnb_01_cleaning.ipynb   # notebook que importa y ejecuta la limpieza
├── listings.csv.gz            # snapshot crudo incluido en el repo
├── src/
│   ├── __init__.py
│   └── cleaning.py            # parseo, limpieza, métricas y exportación
├── tests/
│   ├── conftest.py
│   └── test_cleaning.py
├── data/
│   ├── raw/                   # opcional: listings.csv.gz descargado
│   └── clean/                 # CSVs generados por el pipeline
│       ├── airbnb_buenosaires_completo.csv
│       └── airbnb_buenosaires_clean.csv
├── img/                       # gráficos generados por el notebook
├── requirements.txt
├── pyproject.toml
├── .github/workflows/ci.yml
└── README.md
```

`data/clean/*.csv` e `img/*.png` se generan al ejecutar el pipeline y no se versionan.

---

## Pasos del proceso de limpieza

### 1. Carga y validación
Se localiza `listings.csv.gz` con `pathlib.Path` (carpeta actual, raíz o `data/raw/`) y se crean `data/clean/` e `img/` si no existen. Al inicio se verifica que estén las columnas críticas (`id`, `price`, `room_type`, `neighbourhood_cleansed`, `host_is_superhost`, `review_scores_rating`, `number_of_reviews`, `bedrooms`, `bathrooms`, `accommodates`, entre otras). Si falta alguna, el pipeline lanza `MissingColumnsError`.

### 2. Selección de columnas
Se conservan las columnas necesarias para el análisis de precios, barrios y tipo de alojamiento. Si existe `bathrooms_text`, se usa para completar `bathrooms` cuando el número viene vacío.

### 3. Duplicados
Se eliminan filas duplicadas y duplicados por `id`, y se reporta cuántas se removieron.

### 4. Parseo de `price`
La función de parseo acepta:
- formato anglosajón: `"$1,200.00"`, `"$186,530.00"`
- formato latino/europeo: `"$1.200,00"`

Los valores inválidos pasan por `pd.to_numeric(..., errors="coerce")`. El reporte indica cuántos precios faltaban y cuántos no se pudieron parsear.

### 5. Tipos y nulos

| Columna | Decisión | Justificación |
|---|---|---|
| `price` nulo, no parseable o `== 0` | Eliminar fila | Sin precio válido no entra al análisis |
| `review_scores_rating` | Dejar `NaN` | Nulo significa sin reseñas; imputar `0` sesgaría los promedios |
| `tiene_resenas` | `number_of_reviews > 0` | Conserva la distinción entre “sin reseñas” y “mal puntuado” |
| `host_is_superhost` | Validar únicos, mapear `t`/`f`, nulo → `False` | Los valores no reconocidos se reportan y no se convierten en silencio |
| `neighbourhood_cleansed` | Eliminar nulos y normalizar | El barrio es esencial para el análisis geográfico |
| `bedrooms` / `bathrooms` / `accommodates` | Mediana por `room_type`, fallback a mediana global | Cubre grupos enteros nulos y evita dejar huecos imputables |

### 6. Barrios
La normalización ocurre **antes** de separar el dataset completo y el filtrado. Se aplica `strip`, se colapsan espacios y se capitaliza cada palabra, dejando `de`, `del`, `la`, `las` y `los` en minúscula cuando no son la primera palabra. Los apóstrofos no se rompen (`Villa O'Higgins`). Se reportan los barrios únicos antes y después.

### 7. Outliers
El IQR se calcula por `room_type`. Si un grupo es chico o su IQR es 0, se usa el IQR global. Así un departamento entero caro no se marca solo por compararlo contra habitaciones más baratas.

Se exportan dos archivos:
- `data/clean/airbnb_buenosaires_completo.csv` — limpieza completa, con precios extremos
- `data/clean/airbnb_buenosaires_clean.csv` — misma limpieza, sin outliers de precio

### 8. Columnas derivadas
- `es_dpto_completo` — el listado es `Entire home/apt`
- `tiene_resenas` — tiene al menos una reseña
- `segmento_precio` — cuartiles `económico` / `moderado` / `premium` / `lujo`, con `pd.qcut(..., duplicates="drop")` y etiquetas dinámicas para evitar `ValueError: Bin edges must be unique`

---

## Resultados sobre el `listings.csv.gz` incluido

Métricas obtenidas al correr el pipeline sobre el archivo commiteado:

| Métrica | Valor |
|---|---|
| Filas originales | 453 |
| Columnas originales | 85 |
| Precios parseados | 0 |
| Precios faltantes | 453 |
| Duplicados removidos | 0 |
| Filas en dataset completo | 0 |
| Filas en dataset sin outliers | 0 |
| Barrios únicos en el crudo | 15 |

El dataset limpio queda vacío porque todas las filas carecen de `price`. El pipeline termina sin `FileNotFoundError` y deja los CSV con encabezado en `data/clean/`. Para obtener métricas de precios hace falta un snapshot con esa columna poblada, por ejemplo el de Buenos Aires en `data/raw/`.

---

## Cómo ejecutar

### Requisitos

```bash
python -m pip install -r requirements.txt
```

### Notebook

```bash
git clone https://github.com/Hnnno/limpieza-de-datos-airbnb.git
cd limpieza-de-datos-airbnb
python -m pip install -r requirements.txt
jupyter notebook airbnb_01_cleaning.ipynb
```

Ejecutá todas las celdas en orden. El notebook busca `listings.csv.gz` en `data/raw/` o en la raíz, así que no hace falta mover el archivo commiteado.

### Script

```bash
python -m src.cleaning
```

### Tests y lint

```bash
ruff check .
pytest
```

El workflow `.github/workflows/ci.yml` corre esos dos comandos en cada push y pull request.

---

## Tecnologías

- Python 3.10+
- pandas
- numpy
- matplotlib
- seaborn
- Jupyter Notebook
- pytest
- ruff

---

## Autor

Proyecto de portafolio personal. Datos públicos de [Inside Airbnb](http://insideairbnb.com).
