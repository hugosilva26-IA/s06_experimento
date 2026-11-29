# DECLARACIÓN DE USO DE IA
# Herramienta: Gemini
# Para qué la usamos: Adaptar la plantilla de estructura y metadatos al caso de Brisa Gestión Energética, verificar la auditoría inicial de columnas, estructurar la reserva temporal de prueba y añadir el pipeline de preprocesamiento y validación temporal en desarrollo.
# Qué cambiamos o rechazamos, y por qué: Eliminamos dependencias gráficas innecesarias (matplotlib), sustituimos el alcance de Atiende+ por las condiciones reales de predicción a las 20:00 del día anterior y construimos pliegues temporales por fechas únicas para no dividir un mismo día entre entrenamiento y validación.

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


# ---------------------------------------------------------------------
# 1. CONFIGURACIÓN Y METADATOS DEL ALCANCE DEL EXPERIMENTO
# ---------------------------------------------------------------------

RANDOM_STATE = 42
CARPETA_SCRIPT = Path(__file__).resolve().parent
CSV_POR_DEFECTO = CARPETA_SCRIPT / "consumo_edificios_brisa.csv"

# Reservamos el último trimestre de 2025 como prueba final (3 meses futuros)
FECHA_CORTE_TEST = "2025-10-01"
N_PLIEGUES_VALIDACION = 5

METADATOS_ESTUDIO = {
    "Dataset": "consumo_edificios_brisa.csv",
    "Propósito": (
        "Evaluar de forma honesta si un modelo de aprendizaje automático puede "
        "anticipar a las 20:00 el consumo eléctrico diario (kWh) de cada edificio "
        "para la jornada siguiente, apoyando la compra de energía y la climatización"
    ),
    "Unidad de análisis": "Un edificio en una fecha concreta (id_edificio + fecha)",
    "Momento de predicción": "Cada tarde a las 20:00 del día t-1 para predecir el día t",
    "Periodo conocido": "Del 2024-01-01 al 2025-12-31 (40 edificios activos; E37-E40 desde 2025-08-01)",
    "Alcance autorizado": (
        "Separar conjunto de prueba antes de preparar variables; validar solo en "
        "desarrollo y consultar test una única vez al cierre"
    ),
}

COLUMNA_OBJETIVO = "consumo_kwh"
COLUMNA_TEMPORAL = "fecha"

COLUMNAS_ESENCIALES = {
    "id_registro",
    "id_edificio",
    "email_responsable",
    "referencia_catastral",
    "fecha",
    "dia_semana",
    "festivo",
    "tipo_edificio",
    "certificacion_energetica",
    "superficie_m2",
    "ocupacion_prevista_pct",
    "temp_prevista_max",
    "temp_prevista_min",
    "consumo_hace_7_dias_kwh",
    "consumo_dia_anterior_kwh",
    "temp_real_media",
    "consumo_semana_kwh",
    "consumo_kwh",
}


# ---------------------------------------------------------------------
# 2. CARGA Y AUDITORÍA ESTRUCTURAL BÁSICA (SIN EXPLORAR TEST)
# ---------------------------------------------------------------------

def cargar_y_auditar(ruta_csv: Path) -> pd.DataFrame:
    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encuentra el CSV en: {ruta_csv}")

    df = pd.read_csv(ruta_csv)

    faltantes = COLUMNAS_ESENCIALES - set(df.columns)
    sobrantes = set(df.columns) - COLUMNAS_ESENCIALES
    if faltantes or sobrantes:
        raise ValueError(
            f"Esquema inesperado. Faltan: {sorted(faltantes)} | Sobran: {sorted(sobrantes)}"
        )

    df[COLUMNA_TEMPORAL] = pd.to_datetime(df[COLUMNA_TEMPORAL], format="%Y-%m-%d")
    # Ordenamos cronológicamente desde la carga porque el archivo original viene desordenado
    df = df.sort_values([COLUMNA_TEMPORAL, "id_edificio"]).reset_index(drop=True)

    print("=== 1. METADATOS DEL EXPERIMENTO ===")
    for clave, valor in METADATOS_ESTUDIO.items():
        print(f"- {clave}: {valor}")

    print("\n=== 2. AUDITORÍA ESTRUCTURAL DEL ARCHIVO ===")
    print(f"Filas totales: {len(df):,} | Columnas: {df.shape[1]}")
    print(f"Rango de fechas: {df[COLUMNA_TEMPORAL].min().date()} a {df[COLUMNA_TEMPORAL].max().date()}")
    print(f"Edificios únicos: {df['id_edificio'].nunique()}")
    print("\nAusencias por columna (dataset completo antes de particionar):")
    nulos = df.isna().sum()
    print(nulos[nulos > 0].to_string())

    return df


# ---------------------------------------------------------------------
# 3. EXCLUSIONES Y MOTIVO (DISPONIBILIDAD A LAS 20:00 Y PRIVACIDAD)
# ---------------------------------------------------------------------

EXCLUSIONES_CON_MOTIVO = {
    "consumo_kwh": "Variable objetivo (y); se registra a las 23:59 de la jornada objetivo.",
    "temp_real_media": "Fuga de información: se registra al finalizar la jornada objetivo; no existe a las 20:00 del día anterior.",
    "consumo_semana_kwh": "Fuga de información: suma la semana natural completa (lunes a domingo), incluyendo el día objetivo y posteriores.",
    "email_responsable": "Privacidad / minimización de datos: dato personal identificativo innecesario para predecir demanda.",
    "referencia_catastral": "Identificador catastral redundante con id_edificio e innecesario para generalizar.",
    "id_registro": "Identificador técnico de consolidación de fila sin señal predictiva.",
    "fecha": "Variable de control temporal para ordenar y particionar (no entra como texto crudo al estimador).",
    "consumo_dia_anterior_kwh" : "Variable que choca y supera el límite de hora diario a las 20:00",
}

COLUMNAS_ENTRADAS = [
    "id_edificio",
    "dia_semana",
    "festivo",
    "tipo_edificio",
    "certificacion_energetica",
    "superficie_m2",
    "ocupacion_prevista_pct",
    "temp_prevista_max",
    "temp_prevista_min",
    "consumo_hace_7_dias_kwh",
]


def verificar_auditoria_columnas() -> None:
    # Garantiza que las 18 columnas están clasificadas explícitamente sin omisiones
    clasificadas = set(COLUMNAS_ENTRADAS) | set(EXCLUSIONES_CON_MOTIVO.keys())
    if clasificadas != COLUMNAS_ESENCIALES:
        raise AssertionError("Existen columnas sin clasificar entre entradas y exclusiones.")

    print("\n=== 3. AUDITORÍA DE VARIABLES (DISPONIBILIDAD A LAS 20:00) ===")
    print(f"Columnas conservadas como entradas X ({len(COLUMNAS_ENTRADAS)}):")
    for col in COLUMNAS_ENTRADAS:
        print(f"  + {col}")

    print(f"\nColumnas excluidas o separadas ({len(EXCLUSIONES_CON_MOTIVO)}):")
    for col, motivo in EXCLUSIONES_CON_MOTIVO.items():
        print(f"  - {col}: {motivo}")


# ---------------------------------------------------------------------
# 4. RESERVA DEL CONJUNTO DE PRUEBA (TEST)
# ---------------------------------------------------------------------

def reservar_test(df: pd.DataFrame, fecha_corte: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    corte = pd.Timestamp(fecha_corte)
    df_desarrollo = df[df[COLUMNA_TEMPORAL] < corte].copy().reset_index(drop=True)
    df_test = df[df[COLUMNA_TEMPORAL] >= corte].copy().reset_index(drop=True)

    print("\n=== 4. RESERVA DEL CONJUNTO DE PRUEBA (CERRADO HASTA EL FINAL) ===")
    print(f"Criterio de corte temporal: {COLUMNA_TEMPORAL} >= {fecha_corte}")
    print(
        f"- Desarrollo: {len(df_desarrollo):,} filas ({len(df_desarrollo)/len(df):.1%}) | "
        f"{df_desarrollo[COLUMNA_TEMPORAL].min().date()} a {df_desarrollo[COLUMNA_TEMPORAL].max().date()} | "
        f"{df_desarrollo['id_edificio'].nunique()} edificios"
    )
    print(
        f"- Prueba (test): {len(df_test):,} filas ({len(df_test)/len(df):.1%}) | "
        f"{df_test[COLUMNA_TEMPORAL].min().date()} a {df_test[COLUMNA_TEMPORAL].max().date()} | "
        f"{df_test['id_edificio'].nunique()} edificios"
    )
    return df_desarrollo, df_test


# ---------------------------------------------------------------------
# 5. PREPROCESAMIENTO Y VALIDACIÓN TEMPORAL EN DESARROLLO
# ---------------------------------------------------------------------

def construir_preprocesador() -> ColumnTransformer:
    cols_numericas = [
        "superficie_m2",
        "ocupacion_prevista_pct",
        "temp_prevista_max",
        "temp_prevista_min",
        "consumo_hace_7_dias_kwh",
    ]
    cols_nominales = ["id_edificio", "dia_semana", "tipo_edificio"]
    cols_ordinales = ["certificacion_energetica"]
    cols_binarias = ["festivo"]

    pipe_numerico = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="median", add_indicator=True)),
            ("escalador", StandardScaler()),
        ]
    )

    pipe_nominal = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="constant", fill_value="No registrado")),
            ("codificador", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    pipe_ordinal = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="constant", fill_value="Desconocida")),
            (
                "codificador",
                OrdinalEncoder(
                    categories=[["A", "B", "C", "D", "E", "F", "G"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
            ("escalador", StandardScaler()),
        ]
    )

    pipe_binario = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="most_frequent")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numericas", pipe_numerico, cols_numericas),
            ("nominales", pipe_nominal, cols_nominales),
            ("ordinal", pipe_ordinal, cols_ordinales),
            ("binarias", pipe_binario, cols_binarias),
        ],
        remainder="drop",
    )


def generar_pliegues_temporales(
    df_desarrollo: pd.DataFrame, n_splits: int = N_PLIEGUES_VALIDACION
) -> list[tuple[np.ndarray, np.ndarray]]:
    # Dividimos sobre fechas únicas ordenadas para no repartir distintos edificios del mismo día
    fechas_unicas = np.sort(df_desarrollo[COLUMNA_TEMPORAL].unique())
    tscv = TimeSeriesSplit(n_splits=n_splits)

    pliegues = []
    for idx_f_train, idx_f_val in tscv.split(fechas_unicas):
        fechas_train = set(fechas_unicas[idx_f_train])
        fechas_val = set(fechas_unicas[idx_f_val])

        idx_train = df_desarrollo.index[df_desarrollo[COLUMNA_TEMPORAL].isin(fechas_train)].to_numpy()
        idx_val = df_desarrollo.index[df_desarrollo[COLUMNA_TEMPORAL].isin(fechas_val)].to_numpy()
        pliegues.append((idx_train, idx_val))

    return pliegues


def validar_en_desarrollo(
    df_desarrollo: pd.DataFrame, n_splits: int = N_PLIEGUES_VALIDACION
) -> dict[str, np.ndarray]:
    X_dev = df_desarrollo[COLUMNAS_ENTRADAS]
    y_dev = df_desarrollo[COLUMNA_OBJETIVO]

    pliegues = generar_pliegues_temporales(df_desarrollo, n_splits=n_splits)

    print(f"\n=== 5. VALIDACIÓN TEMPORAL EN DESARROLLO ({n_splits} BLOQUES CRECIENTES) ===")
    for i, (idx_tr, idx_va) in enumerate(pliegues, start=1):
        f_tr_ini = df_desarrollo.loc[idx_tr, COLUMNA_TEMPORAL].min().date()
        f_tr_fin = df_desarrollo.loc[idx_tr, COLUMNA_TEMPORAL].max().date()
        f_va_ini = df_desarrollo.loc[idx_va, COLUMNA_TEMPORAL].min().date()
        f_va_fin = df_desarrollo.loc[idx_va, COLUMNA_TEMPORAL].max().date()
        print(
            f"- Pliegue {i}: Train [{f_tr_ini} a {f_tr_fin}] ({len(idx_tr):,} filas) | "
            f"Validación [{f_va_ini} a {f_va_fin}] ({len(idx_va):,} filas)"
        )

    pipeline_baseline = Pipeline(
        steps=[
            ("preprocesador", construir_preprocesador()),
            ("modelo", DummyRegressor(strategy="median")),
        ]
    )

    pipeline_ridge = Pipeline(
        steps=[
            ("preprocesador", construir_preprocesador()),
            ("modelo", Ridge(alpha=1.0)),
        ]
    )

    res_base = cross_validate(
        pipeline_baseline,
        X_dev,
        y_dev,
        cv=pliegues,
        scoring="neg_mean_absolute_error",
        return_train_score=False,
    )
    res_modelo = cross_validate(
        pipeline_ridge,
        X_dev,
        y_dev,
        cv=pliegues,
        scoring="neg_mean_absolute_error",
        return_train_score=False,
    )

    # Recuperamos el MAE en positivo (kWh)
    mae_base = -res_base["test_score"]
    mae_modelo = -res_modelo["test_score"]

    print("\nResultados por pliegue (MAE en kWh, menor es mejor):")
    for i, (mb, mm) in enumerate(zip(mae_base, mae_modelo), start=1):
        mejora = mb - mm
        print(f"  Pliegue {i}: Baseline = {mb:.2f} kWh | Ridge = {mm:.2f} kWh | Mejora = {mejora:+.2f} kWh")

    print("\nResumen de validación:")
    print(
        f"  * Baseline (Dummy median): media = {mae_base.mean():.2f} kWh | "
        f"std (ddof=0) = {mae_base.std():.2f} kWh | rango = [{mae_base.min():.2f}, {mae_base.max():.2f}]"
    )
    print(
        f"  * Modelo (Ridge alpha=1.0): media = {mae_modelo.mean():.2f} kWh | "
        f"std (ddof=0) = {mae_modelo.std():.2f} kWh | rango = [{mae_modelo.min():.2f}, {mae_modelo.max():.2f}]"
    )

    return {"baseline": mae_base, "ridge": mae_modelo}


# ---------------------------------------------------------------------
# EJECUCIÓN PRINCIPAL
# ---------------------------------------------------------------------

def main() -> None:
    df = cargar_y_auditar(CSV_POR_DEFECTO)
    verificar_auditoria_columnas()
    df_desarrollo, df_test = reservar_test(df, FECHA_CORTE_TEST)

    X_dev = df_desarrollo[COLUMNAS_ENTRADAS]
    y_dev = df_desarrollo[COLUMNA_OBJETIVO]
    print(f"\nMatrices de desarrollo listas -> X_dev: {X_dev.shape} | y_dev: {y_dev.shape}")

    validar_en_desarrollo(df_desarrollo, n_splits=N_PLIEGUES_VALIDACION)
    print("\nConjunto test protegido en memoria sin explorar.")


if __name__ == "__main__":
    main()