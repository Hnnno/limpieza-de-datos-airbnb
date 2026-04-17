# Airbnb Buenos Aires — Limpieza de datos

Proyecto de limpieza y exploración inicial de datos reales de listados de Airbnb en Ciudad Autónoma de Buenos Aires. Forma parte de un portafolio de Data Analyst.

---

## Objetivo

Tomar el dataset crudo de Inside Airbnb y transformarlo en un dataset limpio, documentado y listo para análisis. Cada decisión de limpieza está justificada en el notebook.

---

## Dataset

- **Fuente:** [Inside Airbnb](http://insideairbnb.com/get-the-data/) — sección Buenos Aires
- **Archivo:** `listings.csv.gz`
- **Tamaño original:** ~20.000 filas × 75 columnas (varía según el corte mensual)
- **Período:** Ver fecha de descarga en insideairbnb.com

> El archivo `listings.csv.gz` no está incluido en el repositorio por su tamaño. Descargarlo directamente desde la fuente antes de ejecutar el notebook.

---

## Estructura del proyecto

```
airbnb-analysis/
│
├── data/
│   ├── raw/               # listings.csv.gz (descargar manualmente)
│   └── clean/             # airbnb_buenosaires_clean.csv (generado por el notebook)
│
├── notebooks/
│   └── airbnb_01_cleaning.ipynb
│
├── img/                   # Gráficos generados automáticamente
│   ├── img_nulos_por_columna.png
│   ├── img_outliers_precio.png
│   ├── img_top_barrios.png
│   ├── img_precio_por_barrio.png
│   └── img_precio_por_tipo.png
│
└── README.md
```

---

## Pasos del proceso de limpieza

### 1. Carga y exploración inicial
Se cargó el dataset crudo y se evaluó la distribución de nulos por columna antes de tomar cualquier decisión.

### 2. Selección de columnas
De las ~75 columnas originales se seleccionaron 14 relevantes para el análisis de precios por barrio. Esta reducción disminuye el ruido y hace el análisis más enfocado.

### 3. Corrección de tipos de datos
La columna `price` viene como string con formato `"$1.200,00"`. Se limpió y convirtió a `float`. La columna `host_is_superhost` se convirtió de `'t'/'f'` a booleano.

### 4. Manejo de valores nulos

| Columna | Decisión | Justificación |
|---|---|---|
| `price` nulo | Eliminar fila | Sin precio no es posible incluir el listado en ningún análisis |
| `price == 0` | Eliminar fila | Error de carga; no representa un alquiler real |
| `review_scores_rating` | `fillna(0)` | Nulo significa sin reseñas, no puntuación mala |
| `host_is_superhost` | `fillna(False)` | Nulo equivale a no confirmado como superhost |
| `neighbourhood_cleansed` | Eliminar fila | Barrio es esencial para el análisis geográfico |
| `bedrooms` / `bathrooms` | Mediana por `room_type` | Imputa con contexto lógico del tipo de alojamiento |

### 5. Detección de outliers
Se aplicó el método IQR para identificar precios extremos. Se generaron dos versiones del dataset: el completo (incluye listados premium) y el limpio sin outliers (para análisis de precios típicos).

### 6. Normalización de texto
Barrios normalizados con `strip()` + `title()` para evitar duplicados por diferencias de formato.

### 7. Columnas derivadas
Se crearon tres columnas nuevas para facilitar el análisis posterior:
- `es_dpto_completo` — booleano si el listado es un departamento entero
- `tiene_resenas` — booleano si el listado tiene al menos una reseña
- `segmento_precio` — categoría en cuartiles: económico / moderado / premium / lujo

---

## Resultados

| Métrica | Valor |
|---|---|
| Filas originales | ~20.000 |
| Filas en dataset limpio | ~16.000 (varía) |
| Nulos restantes | 0 |
| Barrios únicos | ~48 |

### Hallazgos iniciales

- **Palermo y Recoleta** concentran el mayor volumen de listados de CABA, representando aproximadamente el 30–40% del total.
- Los **departamentos completos** tienen una mediana de precio significativamente mayor que las habitaciones privadas o compartidas.
- El **precio mediano por barrio** varía ampliamente dentro de la misma ciudad, lo que sugiere una segmentación geográfica clara del mercado.

---

## Cómo ejecutar

### Requisitos

```bash
pip install pandas numpy matplotlib seaborn
```

### Pasos

```bash
# 1. Clonar el repositorio
git clone https://github.com/tu-usuario/airbnb-analysis.git
cd airbnb-analysis

# 2. Descargar listings.csv.gz desde insideairbnb.com y moverlo a data/raw/

# 3. Abrir el notebook
jupyter notebook notebooks/airbnb_01_cleaning.ipynb

# 4. Ejecutar todas las celdas en orden (Shift + Enter)
```

El notebook genera automáticamente:
- `data/clean/airbnb_buenosaires_clean.csv`
- Los gráficos en la carpeta `img/`

---

## Tecnologías

- Python 3.10+
- pandas 2.x
- numpy
- matplotlib
- seaborn
- Jupyter Notebook

---

## Próximos pasos

Este notebook es el primero de una serie:

1. `airbnb_01_cleaning.ipynb` — limpieza de datos ✓ (este archivo)
2. `airbnb_02_eda.ipynb` — análisis exploratorio y visualizaciones
3. `airbnb_03_dashboard.ipynb` — dashboard interactivo con Streamlit

---

## Autor

Proyecto de portafolio personal. Datos públicos de [Inside Airbnb](http://insideairbnb.com).