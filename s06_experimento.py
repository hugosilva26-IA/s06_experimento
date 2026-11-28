# DECLARACIÓN DE USO DE IA
# Herramienta: Gemini
# Para qué la usamos: Adaptar la plantilla de estructura y metadatos al caso de Brisa Gestión Energética, verificar la auditoría inicial de columnas y estructurar la reserva temporal de prueba.
# Qué cambiamos o rechazamos, y por qué: Eliminamos dependencias gráficas innecesarias (matplotlib) y sustituimos el alcance de Atiende+ por las condiciones reales de predicción a las 20:00 del día anterior.

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# 1. CONFIGURACIÓN Y METADATOS DEL ALCANCE DEL EXPERIMENTO
# ---------------------------------------------------------------------

RANDOM_STATE = 42
CARPETA_SCRIPT = Path(__file__).resolve().parent
CSV_POR_DEFECTO = CARPETA_SCRIPT / "consumo_edificios_brisa.csv"

# Reservamos el último trimestre de 2025 como prueba final (3 meses futuros)
FECHA_CORTE_TEST = "2025-10-01"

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
    "consumo_dia_anterior_kwh",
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
# EJECUCIÓN PRINCIPAL
# ---------------------------------------------------------------------

def main() -> None:
    df = cargar_y_auditar(CSV_POR_DEFECTO)    
    verificar_auditoria_columnas()
    df_desarrollo, df_test = reservar_test(df, FECHA_CORTE_TEST)

    # Comprobación rápida de que X_dev e y_dev tienen las dimensiones esperadas
    X_dev = df_desarrollo[COLUMNAS_ENTRADAS]
    y_dev = df_desarrollo[COLUMNA_OBJETIVO]
    print(f"\nMatrices de desarrollo listas -> X_dev: {X_dev.shape} | y_dev: {y_dev.shape}")
    print("Conjunto test protegido en memoria sin explorar.")


if __name__ == "__main__":
    main()