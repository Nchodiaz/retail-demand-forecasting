import argparse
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

BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE_DIR
RESULTS_DIR = BASE_DIR / "resultados"

BLOCK = "date_block_num"
PAIR = ["shop_id", "item_id"]
KEYS = [BLOCK, *PAIR]
TARGET = "item_cnt_month"
LAG_FEATURES_TO_CREATE = [1, 2, 3, 6, 12]
AGGREGATES = {
    "item": ["item_id"],
    "cat": ["item_category_id"],
    "shop": ["shop_id"],
    "shop_cat": ["shop_id", "item_category_id"],
}
FEATURE_COLS = (
    KEYS + ["item_category_id", "month"]
    + [f"{TARGET}_lag_{lag}" for lag in LAG_FEATURES_TO_CREATE]
    + [f"{TARGET}_avg_{label}_lag1" for label in AGGREGATES]
)
CLIP_MIN = 0
CLIP_MAX = 20
START_BLOCK = max(LAG_FEATURES_TO_CREATE)
ACTIVE_MONTHS = 6
WINDOWS = (1, 3, 6, 12, None)  # None incluye todos los pares conocidos antes de t.
VALIDATION_BLOCK = 33
VALIDATION_BLOCKS = range(28, VALIDATION_BLOCK + 1)
NAIVE = "naive_lag_1"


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
    logging.info("Tipos de columnas:\n%s", df_sales.dtypes)
    logging.info(f"Describe:\n{df_sales.describe()}")
    logging.info(f"Duplicados en sales_train: {df_sales.duplicated().sum()}")
    logging.info(f"Nulos por columna en sales_train:\n{df_sales.isnull().sum()}")

    # Merge
    logging.info("Realizando merge de sales_train con items...")
    # Seleccionar solo columnas necesarias de items para evitar duplicados de nombres si existen
    df = pd.merge(
        df_sales, df_items[["item_id", "item_category_id"]],
        on="item_id", how="left", validate="many_to_one",
    )
    logging.info(f"Dimensiones tras merge: {df.shape}")
    logging.info(
        f"Nulos por columna tras merge:\n{df.isnull().sum()}"
    )  # Verificar nulos post-merge

    return df


def preprocesar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Una fila por mes, tienda y artículo. El precio es solo diagnóstico."""
    if df[KEYS + ["item_category_id", "item_cnt_day"]].isna().any().any():
        raise ValueError("Faltan claves, categorías o cantidades en las transacciones")
    if not np.isfinite(df["item_cnt_day"]).all():
        raise ValueError("Cantidad diaria no finita")

    monthly = df.drop_duplicates().groupby(KEYS, as_index=False, sort=True).agg(
        item_cnt_month=("item_cnt_day", "sum"),
        item_price_mean=("item_price", "mean"),
        item_category_id=("item_category_id", "first"),
    )
    # El orden de KEYS es cronológico. No imputar con medianas de meses futuros.
    monthly["item_price_mean"] = (
        monthly.groupby(PAIR)["item_price_mean"].ffill().fillna(0)
    )
    return monthly


def _features_mes(
    history: dict[int, pd.DataFrame], block: int, pairs: pd.DataFrame
) -> pd.DataFrame:
    """Solo consulta meses anteriores. Las claves de destino se suministran aparte."""
    out = pairs.copy()
    out[BLOCK] = block
    out["month"] = block % 12 + 1
    for lag in LAG_FEATURES_TO_CREATE:
        name = f"{TARGET}_lag_{lag}"
        source = history.get(block - lag)
        if source is None:
            out[name] = 0.0
        else:
            values = source[PAIR + [TARGET]].rename(columns={TARGET: name})
            out = out.merge(values, on=PAIR, how="left", validate="one_to_one")
            out[name] = out[name].fillna(0)

    previous = history.get(block - 1)
    for label, keys in AGGREGATES.items():
        name = f"{TARGET}_avg_{label}_lag1"
        if previous is None:
            out[name] = 0.0
        else:
            means = previous.groupby(keys, as_index=False)[TARGET].mean()
            out = out.merge(
                means.rename(columns={TARGET: name}), on=keys, how="left", validate="many_to_one"
            )
            out[name] = out[name].fillna(0)
    return out


def generar_features(
    df_monthly: pd.DataFrame,
    *,
    bloques: range | None = None,
    active_months: int | None = ACTIVE_MONTHS,
) -> tuple[pd.DataFrame, list[str]]:
    """Construye lags de calendario sin densificar el producto cartesiano.

    Con bloques explícitos se fija la población con información anterior a t
    tanto para entrenar como para evaluar. Sin bloques se conservan las filas
    observadas para inspeccionar los lags, como en la API original.
    """
    if active_months is not None and (type(active_months) is not int or active_months not in WINDOWS):
        raise ValueError("Ventana de actividad inválida")
    if df_monthly.empty or df_monthly.duplicated(KEYS).any():
        raise ValueError("Se necesita una fila única por mes, tienda y artículo")
    if not pd.api.types.is_integer_dtype(df_monthly[BLOCK]):
        raise ValueError("date_block_num debe ser un entero")
    data = df_monthly[KEYS + ["item_category_id", TARGET]]
    if not np.isfinite(data.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Claves o ventas mensuales no finitas")

    meta = PAIR + ["item_category_id"]
    history = {int(t): rows for t, rows in data.groupby(BLOCK)}
    if bloques is not None:
        if not bloques or bloques.step != 1 or bloques.start < START_BLOCK:
            raise ValueError("Intervalo mensual inválido o sin calentamiento suficiente")
        first = 0 if active_months is None else bloques.start - START_BLOCK
        missing = sorted(set(range(first, bloques.stop)) - history.keys())
        if missing:
            raise ValueError(f"Faltan bloques completos en el histórico: {missing}")

    frames = []
    months = sorted(history) if bloques is None else bloques
    for t in months:
        if bloques is None:
            pairs = history[t][meta]
        else:
            first = 0 if active_months is None else t - active_months
            recent = pd.concat([history[b][meta] for b in range(first, t)])
            pairs = recent.drop_duplicates(PAIR, keep="last")
        pairs = pairs.sort_values(PAIR).reset_index(drop=True)
        past = {b: history[b] for b in range(t - START_BLOCK, t) if b in history}
        features = _features_mes(past, t, pairs)
        # Incorporar las etiquetas solo después de fijar población y predictores.
        labels = history[t][PAIR + [TARGET]]
        frame = features.merge(labels, on=PAIR, how="left", validate="one_to_one")
        frame[TARGET] = frame[TARGET].fillna(0).clip(CLIP_MIN, CLIP_MAX)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), FEATURE_COLS.copy()


def dividir_datos(
    df_final: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    validation_block: int = VALIDATION_BLOCK,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Entrena desde el fin del calentamiento hasta t-1 y valida solo en t."""
    if target_col in feature_cols or set(feature_cols) - set(FEATURE_COLS):
        raise ValueError("Solo se admiten predictores disponibles antes del mes objetivo")
    months = df_final[BLOCK]
    train = (months >= START_BLOCK) & (months < validation_block)
    valid = months == validation_block
    X_train, y_train = df_final.loc[train, feature_cols], df_final.loc[train, target_col]
    X_valid, y_valid = df_final.loc[valid, feature_cols], df_final.loc[valid, target_col]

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
    results_path: pathlib.Path | None,
    feature_cols: list[str],
) -> tuple[dict[str, float], str]:
    """Puntúa los tres métodos en las mismas filas. Solo dibuja si hay ruta."""
    forecasts = {NAIVE: X_valid[f"{TARGET}_lag_1"].to_numpy()}
    forecasts.update({name: model.predict(X_valid) for name, model in models.items()})
    predictions_dict = {
        name: np.clip(pred, CLIP_MIN, CLIP_MAX) for name, pred in forecasts.items()
    }
    actual = y_valid.clip(CLIP_MIN, CLIP_MAX)
    rmse_results = {
        name: float(mean_squared_error(actual, pred) ** 0.5)
        for name, pred in predictions_dict.items()
    }
    best_model_name = min(rmse_results, key=rmse_results.get)
    if results_path is None:
        return rmse_results, best_model_name

    results_path.mkdir(parents=True, exist_ok=True)
    # Visualizaciones
    logging.info("Generando visualizaciones...")

    # Scatter plot: y_valid vs. predicciones clippeadas del mejor modelo
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=actual, y=predictions_dict[best_model_name], alpha=0.5)
    plt.plot(
        [actual.min(), actual.max()],
        [actual.min(), actual.max()],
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
    finally:
        plt.close()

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
        finally:
            plt.close()
    else:
        logging.warning("Modelo RandomForest no encontrado, no se generará gráfico de importancia.")

    return rmse_results, best_model_name


def _cobertura(monthly: pd.DataFrame, valid: pd.DataFrame, t: int) -> dict:
    """El universo común se fija antes de consultar las ventas del mes t."""
    known = monthly.loc[monthly[BLOCK] < t, PAIR].drop_duplicates()
    known_idx = pd.MultiIndex.from_frame(known)
    keys = pd.MultiIndex.from_frame(valid[PAIR])
    if not keys.is_unique or not keys.isin(known_idx).all():
        raise ValueError("La validación contiene pares duplicados o desconocidos")
    actual = monthly.loc[monthly[BLOCK] == t].set_index(PAIR)[TARGET].clip(CLIP_MIN, CLIP_MAX)
    # Fuera de la ventana el pronóstico es cero para todos los métodos.
    prior = actual.index.isin(known_idx)
    selected = actual.index.isin(keys)
    return {
        "n_common": len(known),
        "units": float(actual[selected].sum()),
        "total_units": float(actual.sum()),
        "new_pairs": int((~prior).sum()),
        "new_units": float(actual[~prior].sum()),
        "excluded_sse": float(actual[prior & ~selected].pow(2).sum()),
    }


def resumir_rmse(scores: pd.DataFrame) -> pd.DataFrame:
    """Media por mes y RMSE conjunto ponderado por el número de ejemplos."""
    rows = []
    for model, group in scores.groupby("model", sort=False):
        row = {
            "model": model,
            "months": len(group),
            "n_valid": int(group["n_valid"].sum()),
            "mean_monthly_rmse": group["rmse"].mean(),
            "pooled_rmse": np.sqrt(np.average(group["rmse"] ** 2, weights=group["n_valid"])),
        }
        if "common_rmse" in group:
            total = group["total_units"].sum()
            row.update(
                n_common=int(group["n_common"].sum()),
                common_rmse=np.sqrt(np.average(group["common_rmse"] ** 2, weights=group["n_common"])),
                unit_coverage=group["units"].sum() / total if total else np.nan,
                new_pairs=int(group["new_pairs"].sum()),
                new_units=group["new_units"].sum(),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def validar_rolling_origin(
    monthly: pd.DataFrame,
    bloques: range = VALIDATION_BLOCKS,
    results_path: pathlib.Path | None = None,
    *,
    active_months: int | None = ACTIVE_MONTHS,
) -> pd.DataFrame:
    """Horizonte de un mes, ventana expansiva y ajuste nuevo en cada origen."""
    if not bloques or bloques.step != 1 or bloques.start <= START_BLOCK:
        raise ValueError("Se necesita un intervalo consecutivo con entrenamiento previo")
    panel, columns = generar_features(
        monthly, bloques=range(START_BLOCK, bloques.stop), active_months=active_months
    )
    rows = []
    for t in bloques:
        X_train, y_train, X_valid, y_valid = dividir_datos(panel, TARGET, columns, t)
        models = entrenar_modelos(X_train, y_train)
        errors, best = evaluar_modelos(
            models, X_valid, y_valid, results_path if t == bloques[-1] else None, columns
        )
        stats = _cobertura(monthly, X_valid, t)
        for name, error in errors.items():
            total_sse = len(X_valid) * error ** 2 + stats["excluded_sse"]
            rows.append({
                "train_start": int(X_train[BLOCK].min()),
                "train_end": int(X_train[BLOCK].max()),
                "validation_block": t,
                "n_train": len(X_train),
                "n_valid": len(X_valid),
                "model": name,
                "rmse": error,
                **stats,
                "common_rmse": np.sqrt(total_sse / stats["n_common"]),
            })
        logging.info("Validación en bloque %d: %s", t, errors)
        del X_train, y_train, X_valid, y_valid

    scores = pd.DataFrame(rows)
    if results_path is not None:
        scores.to_csv(results_path / "rolling_origin.csv", index=False)
        resumir_rmse(scores).to_csv(results_path / "resumen_rmse.csv", index=False)
        generar_informe(errors, best, columns, results_path, models,
                        scores=scores, active_months=active_months)
    return scores


def comparar_ventanas(
    monthly: pd.DataFrame, results_path: pathlib.Path, bloques: range = VALIDATION_BLOCKS
) -> pd.DataFrame:
    """Vuelve a ajustar ambos modelos en cada ventana y guarda comparaciones separadas."""
    results_path.mkdir(exist_ok=True, parents=True)
    summaries = []
    for w in WINDOWS:
        name = "all" if w is None else str(w)
        scores = validar_rolling_origin(
            monthly, bloques, results_path / f"window_{name}", active_months=w
        )
        summaries.append(resumir_rmse(scores).assign(window=name))
    result = pd.concat(summaries, ignore_index=True)
    result.to_csv(results_path / "sensitivity.csv", index=False)
    return result


def generar_informe(
    rmse_results: dict[str, float],
    best_model_name: str,
    feature_cols: list[str],
    results_path: pathlib.Path,
    models: dict[str, Any],
    *,
    scores: pd.DataFrame | None = None,
    active_months: int | None = ACTIVE_MONTHS,
):
    """Los gráficos y los parámetros corresponden al último ajuste."""
    params = models["random_forest"].get_params()
    lines = [
        "# Predicción mensual de ventas",
        "",
        "Resultados de los archivos locales. El script no certifica su procedencia.",
        "Se limitan las ventas netas y las predicciones a [0, 20].",
        "El baseline repite el mes natural anterior del mismo par, o cero si falta.",
        "Los lags y las medias se calculan sobre cantidades históricas sin recortar.",
        f"Los predictores son {', '.join(feature_cols)}.",
        f"Random Forest usa n_estimators={params['n_estimators']}, max_depth={params['max_depth']}, "
        f"max_features={params['max_features']}, random_state={params['random_state']}.",
        "",
    ]
    if scores is not None:
        periodo = {
            None: "todo el histórico anterior",
            1: "el mes previo",
        }.get(active_months, f"los {active_months} meses previos")
        lines.extend([
            "## Validación rolling-origin",
            "",
            f"Cada mes incluye los pares con movimientos en {periodo}. "
            "Un par sin transacciones en el mes evaluado recibe cero. Se excluyen altas nuevas "
            "y pares inactivos durante toda la ventana. No se conoce el stock disponible.",
            "Se reentrena hasta t−1 para predecir t. El RMSE conjunto pondera cada fila "
            "por igual y la media mensual pondera cada mes por igual.",
            "",
            "El RMSE común asigna cero a los pares conocidos fuera de la ventana. "
            "Las combinaciones nunca vistas cuentan para la cobertura de unidades.",
            "",
            "| Modelo | Media mensual RMSE | RMSE conjunto | RMSE común | Cobertura |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in resumir_rmse(scores).itertuples():
            lines.append(
                f"| {row.model} | {row.mean_monthly_rmse:.4f} | {row.pooled_rmse:.4f} | "
                f"{row.common_rmse:.5f} | {row.unit_coverage:.1%} |"
            )
        lines.extend([
            "",
            "| Entrenamiento | Mes | Filas train | Filas validación | Modelo | RMSE |",
            "|---|---:|---:|---:|---|---:|",
        ])
        for row in scores.itertuples():
            lines.append(
                f"| {row.train_start}–{row.train_end} | {row.validation_block} | "
                f"{row.n_train} | {row.n_valid} | {row.model} | {row.rmse:.4f} |"
            )
        lines.append("")
    else:
        lines.extend(["Evaluación aislada sobre las filas suministradas.", ""])

    lines.extend(["## Último mes evaluado", ""])
    lines.extend(f"- {name} · RMSE {value:.4f}" for name, value in rmse_results.items())
    lines.extend([
        "",
        f"El gráfico de predicciones corresponde al menor RMSE de ese mes ({best_model_name}). "
        "La importancia de variables corresponde al Random Forest del mismo mes.",
        "",
        "![Predicciones](predicciones_vs_reales.png)",
        "![Importancia](importancia_features_rf.png)",
    ])
    report = results_path / "informe_prediccion_ventas.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Previsión mensual de ventas a un mes")
    parser.add_argument("--data-dir", type=pathlib.Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=pathlib.Path, default=RESULTS_DIR)
    parser.add_argument("--sensitivity", action="store_true",
                        help="Evalúa 1, 3, 6, 12 meses y todo el histórico previo")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    monthly = preprocesar_datos(cargar_datos(args.data_dir))
    if args.sensitivity:
        comparar_ventanas(monthly, args.output_dir)
    else:
        validar_rolling_origin(monthly, results_path=args.output_dir)


if __name__ == "__main__":
    main()
