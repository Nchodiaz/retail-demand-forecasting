import logging
import pathlib
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 1. Configuración Inicial
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE_DIR  # Source CSV files are expected beside this script.
RESULTS_DIR = BASE_DIR / "resultados"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
logging.info(f"Directorio de resultados creado/asegurado en: {RESULTS_DIR}")

# Constantes
TARGET = "item_cnt_month"
LAG_FEATURES_TO_CREATE = [1, 2, 3, 6, 12]
CLIP_MIN = 0
CLIP_MAX = 20
VALIDATION_BLOCK = 33  # Último mes para validación
TRAIN_END_BLOCK = VALIDATION_BLOCK - 1


def cargar_datos(data_path: pathlib.Path) -> pd.DataFrame:
    """
    Carga los datos de ventas y artículos, los une y realiza una inspección inicial.

    Args:
        data_path: Ruta al directorio que contiene los archivos CSV.

    Returns:
        DataFrame combinado con ventas y detalles de artículos.
    """
    logging.info("Iniciando carga de datos...")
    sales_train_path = data_path / "sales_train.csv"
    items_path = data_path / "items.csv"

    try:
        logging.info(f"Intentando leer: {sales_train_path}")
        try:
            df_sales = pd.read_csv(sales_train_path, parse_dates=["date"], dayfirst=True)
        except UnicodeDecodeError:
            logging.warning(
                f"Fallo al leer {sales_train_path} con UTF-8, intentando con ISO-8859-1"
            )
            df_sales = pd.read_csv(
                sales_train_path, parse_dates=["date"], dayfirst=True, encoding="ISO-8859-1"
            )

        logging.info(f"Intentando leer: {items_path}")
        try:
            df_items = pd.read_csv(items_path)
        except UnicodeDecodeError:
            logging.warning(f"Fallo al leer {items_path} con UTF-8, intentando con ISO-8859-1")
            df_items = pd.read_csv(items_path, encoding="ISO-8859-1")

    except FileNotFoundError as e:
        logging.error(
            f"Error: Archivo no encontrado - {e}. Asegúrate de que los archivos CSV estén en {data_path}"
        )
        sys.exit(1)
    except Exception as e:
        logging.error(f"Error inesperado al cargar los datos: {e}")
        sys.exit(1)

    logging.info(f"Dimensiones iniciales - sales_train: {df_sales.shape}, items: {df_items.shape}")

    # 3. Inspección Inicial (parcialmente aquí)
    logging.info("Inspección inicial de sales_train:")
    logging.info(f"Head:\n{df_sales.head()}")
    logging.info(f"Info:\n{df_sales.info()}")  # info() no devuelve string, se loggea directamente
    logging.info(f"Describe:\n{df_sales.describe()}")
    logging.info(f"Duplicados en sales_train: {df_sales.duplicated().sum()}")
    logging.info(f"Nulos por columna en sales_train:\n{df_sales.isnull().sum()}")

    # Merge
    logging.info("Realizando merge de sales_train con items...")
    # Seleccionar solo columnas necesarias de items para evitar duplicados de nombres si existen
    df = pd.merge(df_sales, df_items[["item_id", "item_category_id"]], on="item_id", how="left")
    logging.info(f"Dimensiones tras merge: {df.shape}")
    logging.info(
        f"Nulos por columna tras merge:\n{df.isnull().sum()}"
    )  # Verificar nulos post-merge

    return df


def preprocesar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocesa los datos: elimina duplicados, maneja NaNs (limitado),
    extrae features de fecha y agrega a nivel mensual.

    Args:
        df: DataFrame combinado.

    Returns:
        DataFrame agregado mensualmente.
    """
    logging.info("Iniciando preprocesamiento...")

    # Eliminar duplicados exactos
    initial_rows = len(df)
    df.drop_duplicates(inplace=True)
    rows_after_duplicates = len(df)
    logging.info(f"Se eliminaron {initial_rows - rows_after_duplicates} filas duplicadas.")

    # Manejar NaNs (solo item_price como se especificó)
    if df["item_price"].isnull().any():
        logging.warning(
            "Se encontraron NaNs en 'item_price'. Rellenando con la mediana por 'item_id'."
        )
        # Calcular mediana por item_id y mapear
        median_prices = df.groupby("item_id")["item_price"].transform("median")
        df["item_price"] = df["item_price"].fillna(median_prices)
        # Si aún quedan NaNs (items sin precio en todo el dataset), rellenar con mediana global
        if df["item_price"].isnull().any():
            global_median = df["item_price"].median()
            logging.warning(
                f"Aún quedan NaNs en 'item_price'. Rellenando con la mediana global: {global_median}"
            )
            df["item_price"] = df["item_price"].fillna(global_median)

    # Verificar otros NaNs
    if df.isnull().sum().sum() > 0:
        logging.warning(
            f"Persisten NaNs en otras columnas después del manejo de 'item_price':\n{df.isnull().sum()[df.isnull().sum() > 0]}"
        )
        # Additional imputation rules can be added if the source data changes.

    # Extraer features de fecha
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    logging.info("Extraídas columnas 'year' y 'month'.")

    # Keep revenue available for future feature engineering and diagnostics.
    df["item_revenue"] = df["item_price"] * df["item_cnt_day"]
    logging.info("Creada columna 'item_revenue'.")

    # Agregación Mensual
    logging.info("Agregando datos a nivel mensual...")
    df_monthly = df.groupby(["date_block_num", "shop_id", "item_id"], as_index=False).agg(
        item_cnt_month=("item_cnt_day", "sum"),
        item_price_mean=("item_price", "mean"),
        item_category_id=(
            "item_category_id",
            "first",
        ),  # Asume que category_id no cambia para un item_id
    )
    # Renombrar explícitamente si agg no lo hace como se espera (depende de versión pandas)
    # df_monthly.rename(columns={'item_cnt_day': 'item_cnt_month'}, inplace=True) # Ya se hace en agg

    logging.info(f"Dimensiones tras agregación mensual: {df_monthly.shape}")
    logging.info(f"Head del dataframe mensual:\n{df_monthly.head()}")

    return df_monthly


def generar_features(df_monthly: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Genera características de lag, agregadas y temporales. Rellena NaNs y clippea el target.

    Args:
        df_monthly: DataFrame agregado mensualmente.

    Returns:
        DataFrame final con todas las características.
    """
    logging.info("Iniciando ingeniería de características...")
    df_final = df_monthly.copy()

    # Lag Features
    logging.info(f"Creando lag features para {TARGET} con lags: {LAG_FEATURES_TO_CREATE}")
    for lag in LAG_FEATURES_TO_CREATE:
        feature_name = f"{TARGET}_lag_{lag}"
        logging.debug(f"Creando feature: {feature_name}")
        # Ordenar es crucial para que shift funcione correctamente por grupo
        df_final = df_final.sort_values(["shop_id", "item_id", "date_block_num"])
        df_final[feature_name] = df_final.groupby(["shop_id", "item_id"])[TARGET].shift(lag)

    # Features Agregadas (Promedios Históricos usando Lags) - Lag 1
    logging.info("Creando features agregadas (promedios históricos con lag 1)...")
    lag = 1

    # Promedio item_cnt_month por item_id (lag 1)
    logging.debug("Calculando promedio por item_id (lag 1)")
    mean_item_lag = df_final.groupby(["date_block_num", "item_id"])[TARGET].mean().reset_index()
    mean_item_lag.rename(columns={TARGET: "item_cnt_month_avg_item_lag1"}, inplace=True)
    mean_item_lag["date_block_num"] += lag  # Ajustar para el merge
    df_final = pd.merge(df_final, mean_item_lag, on=["date_block_num", "item_id"], how="left")
    logging.debug(
        f"NaNs en item_cnt_month_avg_item_lag1: {df_final['item_cnt_month_avg_item_lag1'].isnull().sum()}"
    )

    # Promedio item_cnt_month por item_category_id (lag 1)
    logging.debug("Calculando promedio por item_category_id (lag 1)")
    mean_cat_lag = (
        df_final.groupby(["date_block_num", "item_category_id"])[TARGET].mean().reset_index()
    )
    mean_cat_lag.rename(columns={TARGET: "item_cnt_month_avg_cat_lag1"}, inplace=True)
    mean_cat_lag["date_block_num"] += lag
    df_final = pd.merge(
        df_final, mean_cat_lag, on=["date_block_num", "item_category_id"], how="left"
    )
    logging.debug(
        f"NaNs en item_cnt_month_avg_cat_lag1: {df_final['item_cnt_month_avg_cat_lag1'].isnull().sum()}"
    )

    # Promedio item_cnt_month por shop_id (lag 1)
    logging.debug("Calculando promedio por shop_id (lag 1)")
    mean_shop_lag = df_final.groupby(["date_block_num", "shop_id"])[TARGET].mean().reset_index()
    mean_shop_lag.rename(columns={TARGET: "item_cnt_month_avg_shop_lag1"}, inplace=True)
    mean_shop_lag["date_block_num"] += lag
    df_final = pd.merge(df_final, mean_shop_lag, on=["date_block_num", "shop_id"], how="left")
    logging.debug(
        f"NaNs en item_cnt_month_avg_shop_lag1: {df_final['item_cnt_month_avg_shop_lag1'].isnull().sum()}"
    )

    # Promedio item_cnt_month por shop_id/item_category_id (lag 1)
    logging.debug("Calculando promedio por shop_id/item_category_id (lag 1)")
    mean_shop_cat_lag = (
        df_final.groupby(["date_block_num", "shop_id", "item_category_id"])[TARGET]
        .mean()
        .reset_index()
    )
    mean_shop_cat_lag.rename(columns={TARGET: "item_cnt_month_avg_shop_cat_lag1"}, inplace=True)
    mean_shop_cat_lag["date_block_num"] += lag
    df_final = pd.merge(
        df_final,
        mean_shop_cat_lag,
        on=["date_block_num", "shop_id", "item_category_id"],
        how="left",
    )
    logging.debug(
        f"NaNs en item_cnt_month_avg_shop_cat_lag1: {df_final['item_cnt_month_avg_shop_cat_lag1'].isnull().sum()}"
    )

    # Features Temporales
    logging.info("Añadiendo features temporales...")
    # Extraer mes de date_block_num (asumiendo que 0 es Enero 2013)
    df_final["month"] = (df_final["date_block_num"] % 12) + 1
    # Podríamos añadir 'year' si fuera necesario, pero 'month' es lo pedido explícitamente
    # df_final['year'] = (df_final['date_block_num'] // 12) + 2013

    # Rellenar todos los NaNs generados (lags, agregados) con 0
    logging.info("Rellenando NaNs generados en features con 0...")
    feature_cols_generated = [f"{TARGET}_lag_{l}" for l in LAG_FEATURES_TO_CREATE] + [
        "item_cnt_month_avg_item_lag1",
        "item_cnt_month_avg_cat_lag1",
        "item_cnt_month_avg_shop_lag1",
        "item_cnt_month_avg_shop_cat_lag1",
    ]
    for col in feature_cols_generated:
        if col in df_final.columns:  # Verificar si la columna existe (por si acaso)
            df_final[col] = df_final[col].fillna(0)
        else:
            logging.warning(f"La columna generada {col} no se encontró para rellenar NaNs.")

    # Clipping del Target (antes de dividir)
    logging.info(f"Clippeando el target '{TARGET}' entre {CLIP_MIN} y {CLIP_MAX}...")
    df_final[TARGET] = df_final[TARGET].clip(CLIP_MIN, CLIP_MAX)

    # Seleccionar columnas finales (excluir las originales si no se usan como feature)
    # Las features base son las IDs y las temporales
    base_features = ["date_block_num", "shop_id", "item_id", "item_category_id", "month"]
    # Las features generadas son los lags y los promedios
    generated_features = feature_cols_generated
    # Lista final de features para X
    feature_cols = base_features + [
        f for f in generated_features if f in df_final.columns
    ]  # Asegurarse que existen

    logging.info(f"Features finales seleccionadas para X: {feature_cols}")
    logging.info(f"Dimensiones del dataframe final con features: {df_final.shape}")
    logging.info(
        f"Nulos restantes en el dataframe final:\n{df_final.isnull().sum()[df_final.isnull().sum() > 0]}"
    )

    # Retornar solo las columnas relevantes (features + target) y las IDs si son necesarias después
    # Es buena práctica mantener las IDs si se necesitan para análisis posteriores, pero no como features directas si no se codifican
    # Devolveremos todo el dataframe por ahora, la división seleccionará las columnas correctas
    return df_final, feature_cols


def dividir_datos(
    df_final: pd.DataFrame, target_col: str, feature_cols: list[str]
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Divide los datos en conjuntos de entrenamiento y validación basados en date_block_num.

    Args:
        df_final: DataFrame con todas las características.
        target_col: Nombre de la columna objetivo.
        feature_cols: Lista de nombres de las columnas de características.

    Returns:
        Tupla con X_train, y_train, X_valid, y_valid.
    """
    logging.info(
        f"Dividiendo datos en entrenamiento (hasta bloque {TRAIN_END_BLOCK}) y validación (bloque {VALIDATION_BLOCK})..."
    )

    # Filtrar bloques con suficientes datos para lags (empezar desde el lag máximo)
    start_block = max(LAG_FEATURES_TO_CREATE)
    logging.info(f"Excluyendo bloques anteriores a {start_block} para asegurar datos de lag.")
    df_filtered = df_final[df_final["date_block_num"] >= start_block].copy()

    train_set = df_filtered[df_filtered["date_block_num"] <= TRAIN_END_BLOCK]
    valid_set = df_filtered[df_filtered["date_block_num"] == VALIDATION_BLOCK]

    X_train = train_set[feature_cols]
    y_train = train_set[target_col]
    X_valid = valid_set[feature_cols]
    y_valid = valid_set[target_col]

    logging.info(
        f"Dimensiones: X_train={X_train.shape}, y_train={y_train.shape}, X_valid={X_valid.shape}, y_valid={y_valid.shape}"
    )

    # Reject unexpected missing or infinite inputs before the estimators run.
    for name, features, target in (("train", X_train, y_train), ("validation", X_valid, y_valid)):
        if features.empty or target.empty:
            raise ValueError(f"{name}: no rows in the selected time window")
        invalid = ~np.isfinite(features.to_numpy(dtype=float, na_value=np.nan))
        if invalid.any():
            bad_cols = features.columns[invalid.any(axis=0)].tolist()
            raise ValueError(f"{name}: non-finite feature values in {bad_cols}")
        if not np.isfinite(target.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"{name}: non-finite target values")

    return X_train, y_train, X_valid, y_valid


def entrenar_modelos(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, Any]:
    """
    Entrena los modelos LinearRegression y RandomForestRegressor.

    Args:
        X_train: DataFrame de características de entrenamiento.
        y_train: Series del objetivo de entrenamiento.

    Returns:
        Diccionario con los modelos entrenados.
    """
    logging.info("Entrenando modelos...")
    models = {}

    # Regresión Lineal
    logging.info("Entrenando LinearRegression...")
    model_lr = LinearRegression()
    model_lr.fit(X_train, y_train)
    models["linear_regression"] = model_lr
    logging.info("LinearRegression entrenado.")

    # Random Forest
    logging.info("Entrenando RandomForestRegressor...")
    model_rf = RandomForestRegressor(
        n_estimators=100, max_depth=5, random_state=42, n_jobs=-1, max_features=0.5
    )  # Añadido max_features
    model_rf.fit(X_train, y_train)
    models["random_forest"] = model_rf
    logging.info("RandomForestRegressor entrenado.")

    return models


def evaluar_modelos(
    models: dict[str, Any],
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    results_path: pathlib.Path,
    feature_cols: list[str],
) -> tuple[dict[str, float], str]:
    """
    Evalúa los modelos usando RMSE en el conjunto de validación (con clipping),
    guarda gráficos y determina el mejor modelo.

    Args:
        models: Diccionario con los modelos entrenados.
        X_valid: DataFrame de características de validación.
        y_valid: Series del objetivo de validación.
        results_path: Ruta para guardar los resultados (gráficos).
        feature_cols: Lista de nombres de features (para importancia).


    Returns:
        Tupla con diccionario de resultados RMSE y nombre del mejor modelo.
    """
    logging.info("Evaluando modelos...")
    rmse_results = {}
    predictions_dict = {}  # Para guardar predicciones del mejor modelo

    for name, model in models.items():
        logging.info(f"Evaluando {name}...")
        predictions = model.predict(X_valid)
        predictions_clipped = predictions.clip(CLIP_MIN, CLIP_MAX)
        predictions_dict[name] = predictions_clipped  # Guardar predicciones clippeadas

        rmse = mean_squared_error(y_valid, predictions_clipped) ** 0.5
        rmse_results[name] = rmse
        logging.info(f"RMSE {name} (predicciones clippeadas): {rmse:.4f}")

    # Identificar mejor modelo
    best_model_name = min(rmse_results, key=rmse_results.get)
    logging.info(
        f"Mejor modelo (menor RMSE): {best_model_name} con RMSE={rmse_results[best_model_name]:.4f}"
    )

    # Visualizaciones
    logging.info("Generando visualizaciones...")

    # Scatter plot: y_valid vs. predicciones clippeadas del mejor modelo
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_valid, y=predictions_dict[best_model_name], alpha=0.5)
    plt.plot(
        [y_valid.min(), y_valid.max()],
        [y_valid.min(), y_valid.max()],
        "--",
        color="red",
        label="Ideal",
    )  # Línea ideal
    plt.title(f"Predicciones ({best_model_name}) vs. Valores Reales (Validación)")
    plt.xlabel("Valores Reales (item_cnt_month)")
    plt.ylabel("Predicciones Clippeadas (item_cnt_month)")
    plt.legend()
    plt.grid(True)
    scatter_path = results_path / "predicciones_vs_reales.png"
    try:
        plt.savefig(scatter_path)
        logging.info(f"Gráfico scatter guardado en: {scatter_path}")
    except Exception as e:
        logging.error(f"No se pudo guardar el gráfico scatter: {e}")
    plt.close()  # Cerrar figura para liberar memoria

    # Bar chart (Importancia de Features RF)
    if "random_forest" in models:
        logging.info("Generando gráfico de importancia de features para RandomForest...")
        rf_model = models["random_forest"]
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]  # Ordenar de mayor a menor

        plt.figure(figsize=(12, 8))
        plt.title("Importancia de Features (Random Forest)")
        # Usar feature_cols que se pasaron a la función
        plt.bar(range(X_valid.shape[1]), importances[indices], align="center")
        plt.xticks(range(X_valid.shape[1]), np.array(feature_cols)[indices], rotation=90)
        plt.xlabel("Feature")
        plt.ylabel("Importancia")
        plt.tight_layout()  # Ajustar layout para que no se solapen las etiquetas
        feature_importance_path = results_path / "importancia_features_rf.png"
        try:
            plt.savefig(feature_importance_path)
            logging.info(
                f"Gráfico de importancia de features guardado en: {feature_importance_path}"
            )
        except Exception as e:
            logging.error(f"No se pudo guardar el gráfico de importancia de features: {e}")
        plt.close()
    else:
        logging.warning("Modelo RandomForest no encontrado, no se generará gráfico de importancia.")

    return rmse_results, best_model_name


def generar_informe(
    rmse_results: dict[str, float],
    best_model_name: str,
    feature_cols: list[str],
    results_path: pathlib.Path,
    models: dict[str, Any],
):
    """
    Genera un informe en Markdown resumiendo el proceso y los resultados.

    Args:
        rmse_results: Diccionario con los resultados RMSE.
        best_model_name: Nombre del mejor modelo.
        feature_cols: Lista de features utilizadas.
        results_path: Ruta para guardar el informe.
        models: Estimadores ajustados, para documentar sus hiperparámetros reales.
    """
    logging.info("Generando informe en Markdown...")
    report_path = results_path / "informe_prediccion_ventas.md"
    features_lags = [f for f in feature_cols if "_lag_" in f and "avg" not in f]
    features_agg = [f for f in feature_cols if "_avg_" in f]
    features_temp = [
        f for f in feature_cols if f in ["month", "year", "date_block_num"]
    ]  # Incluir date_block_num si se usa
    features_ids = [f for f in feature_cols if f in ["shop_id", "item_id", "item_category_id"]]

    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# Informe de Predicción de Ventas Mensuales\n\n")
            f.write("## Resumen del Problema\n")
            f.write(
                "El objetivo es predecir la demanda mensual futura (`item_cnt_month`) para cada combinación de tienda (`shop_id`) y producto (`item_id`) utilizando datos históricos de ventas.\n\n"
            )

            f.write("## Datos Utilizados\n")
            f.write("- `sales_train.csv`: Datos históricos de ventas diarias.\n")
            f.write("- `items.csv`: Información adicional sobre los artículos (categoría).\n\n")
            # Podríamos añadir items_categories.csv y shops.csv si se usaran explícitamente

            f.write("## Pasos Realizados\n")
            f.write(
                "1.  **Carga de Datos:** Se cargaron y unieron los datasets `sales_train.csv` y `items.csv`.\n"
            )
            f.write(
                "2.  **Preprocesamiento:** Se eliminaron duplicados, se manejaron valores nulos básicos y se agregaron los datos a nivel mensual.\n"
            )
            f.write(
                "3.  **Ingeniería de Features:** Se crearon características para capturar dependencias temporales y patrones:\n"
            )
            f.write("    *   **Lags:** Filas históricas observadas del mismo producto/tienda (no necesariamente meses calendario consecutivos).\n")
            f.write(
                "    *   **Agregados:** Promedios históricos de ventas (por item, categoría, tienda, etc.) con lag.\n"
            )
            f.write("    *   **Temporales:** Mes del año.\n")
            f.write(
                "4.  **División de Datos:** Los datos se dividieron en entrenamiento (hasta mes 32) y validación (mes 33).\n"
            )
            f.write(
                "5.  **Entrenamiento:** Se entrenaron dos modelos: Regresión Lineal y Random Forest.\n"
            )
            f.write(
                "6.  **Evaluación:** Se evaluaron los modelos usando RMSE en el conjunto de validación. Las predicciones se clippearon entre 0 y 20 antes de calcular el RMSE.\n"
            )
            f.write(
                "7.  **Visualización:** Se generaron gráficos de predicciones vs. reales y de importancia de features.\n"
            )
            f.write("8.  **Informe:** Se generó este documento.\n\n")

            f.write("## Ingeniería de Features Detallada\n")
            f.write("Se utilizaron las siguientes categorías de features:\n")
            f.write(f"- **Lags del Target (`{TARGET}`):** {', '.join(features_lags)}\n")
            f.write(
                f"- **Promedios Históricos (Agregados con Lag 1):** {', '.join(features_agg)}\n"
            )
            f.write(f"- **Features Temporales:** {', '.join(features_temp)}\n")
            f.write(f"- **Identificadores (usados como features):** {', '.join(features_ids)}\n\n")
            # f.write("Lista completa de features usadas:\n")
            # f.write("```\n" + "\n".join(feature_cols) + "\n```\n\n")

            f.write("## Alcance de la evaluación\n")
            f.write("Evaluación exploratoria limitada a pares tienda-artículo observados en el periodo de validación; no representa una cuadrícula de inventario predefinida.\n\n")
            f.write("## Modelos Entrenados\n")
            f.write("- **LinearRegression:** Modelo lineal simple.\n")
            rf_params = models["random_forest"].get_params()
            f.write(
                f"- **RandomForestRegressor:** Modelo de ensamblado basado en árboles "
                f"(n_estimators={rf_params['n_estimators']}, max_depth={rf_params['max_depth']}).\n\n"
            )

            f.write("## Resultados de Evaluación (RMSE en Validación)\n")
            f.write("| Modelo              | RMSE (Pred. Clipped [0, 20]) |\n")
            f.write("|---------------------|-----------------------------|\n")
            f.writelines(f"| {name:<19} | {rmse:<27.4f} |\n" for name, rmse in rmse_results.items())
            f.write("\n")

            f.write("## Conclusión\n")
            f.write(
                f"El mejor modelo basado en el RMSE en el conjunto de validación es **{best_model_name}** con un RMSE de {rmse_results[best_model_name]:.4f}.\n"
            )
            f.write(
                "Este modelo muestra la mejor capacidad predictiva (según RMSE) para la demanda futura en el mes de validación, después de aplicar clipping a las predicciones.\n"
            )
            f.write(
                "Se recomienda revisar los gráficos generados (`predicciones_vs_reales.png` y `importancia_features_rf.png`) para un análisis más detallado del rendimiento y las características influyentes.\n"
            )

        logging.info(f"Informe guardado en: {report_path}")
    except Exception as e:
        logging.error(f"No se pudo escribir el informe: {e}")


def main():
    """
    Orquesta el pipeline completo de predicción de ventas.
    """
    logging.info("--- Iniciando Pipeline de Predicción de Ventas ---")

    # Pasos del pipeline
    df_raw = cargar_datos(DATA_DIR)
    df_monthly = preprocesar_datos(df_raw)
    # Liberar memoria si es posible
    del df_raw
    import gc

    gc.collect()

    df_final, feature_cols = generar_features(df_monthly)
    # Liberar memoria
    del df_monthly
    gc.collect()

    # Asegurarse de que feature_cols no contiene el target
    if TARGET in feature_cols:
        logging.warning(f"La columna target '{TARGET}' estaba en feature_cols, eliminándola.")
        feature_cols.remove(TARGET)

    X_train, y_train, X_valid, y_valid = dividir_datos(df_final, TARGET, feature_cols)
    # Liberar memoria
    del df_final
    gc.collect()

    models = entrenar_modelos(X_train, y_train)
    rmse_results, best_model_name = evaluar_modelos(
        models, X_valid, y_valid, RESULTS_DIR, feature_cols
    )
    generar_informe(rmse_results, best_model_name, feature_cols, RESULTS_DIR, models)

    logging.info("--- Pipeline completado exitosamente ---")


if __name__ == "__main__":
    main()
