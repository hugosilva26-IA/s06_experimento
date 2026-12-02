# DECLARACIÓN DE USO DE IA
# Herramienta: Gemini
# Para qué la usamos: Adaptar la plantilla de estructura y metadatos al caso de Brisa Gestión Energética, verificar la auditoría inicial de columnas, estructurar la reserva temporal de prueba y añadir el pipeline de preprocesamiento y validación temporal en desarrollo.
# Qué cambiamos o rechazamos, y por qué: Eliminamos dependencias gráficas innecesarias (matplotlib), sustituimos el alcance de Atiende+ por las condiciones reales de predicción a las 20:00 del día anterior y construimos pliegues temporales por fechas únicas para no dividir un mismo día entre entrenamiento y validación.

# Path permite construir rutas a archivos sin depender de cómo se escriben las barras.
from pathlib import Path
# argparse serviría para aceptar opciones al ejecutar el script; aquí se importa, aunque no se usa.
import argparse

# numpy aporta operaciones y tipos numéricos, incluidos los índices que usan los pliegues.
import numpy as np
# pandas se encarga de leer y manejar la tabla de datos.
import pandas as pd
# ColumnTransformer aplica tratamientos distintos a grupos distintos de columnas.
from sklearn.compose import ColumnTransformer
# DummyRegressor crea una referencia sencilla con la que comparar el modelo real.
from sklearn.dummy import DummyRegressor
# SimpleImputer rellena los valores que faltan.
from sklearn.impute import SimpleImputer
# Ridge es el modelo de regresión que se evaluará.
from sklearn.linear_model import Ridge
# TimeSeriesSplit separa los datos respetando el orden temporal.
# cross_validate evalúa un pipeline en varios pliegues.
from sklearn.model_selection import TimeSeriesSplit, cross_validate
# Pipeline encadena pasos de preparación y modelo para que se ajusten juntos.
from sklearn.pipeline import Pipeline
# OneHotEncoder transforma categorías sin orden en indicadores numéricos.
# OrdinalEncoder transforma categorías ordenadas en números.
# StandardScaler centra y escala valores numéricos.
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error


# ---------------------------------------------------------------------
# 1. CONFIGURACIÓN Y METADATOS DEL ALCANCE DEL EXPERIMENTO
# ---------------------------------------------------------------------

# Semilla fija para garantizar reproducibilidad en cualquier operación aleatoria.
RANDOM_STATE = 42
# Carpeta donde vive este archivo .py.
CARPETA_SCRIPT = Path(__file__).resolve().parent
# Si no se indica otra ruta, se busca el CSV junto al script.
CSV_POR_DEFECTO = CARPETA_SCRIPT / "consumo_edificios_brisa.csv"

# Fecha a partir de la que se reserva el último trimestre de 2025 como prueba final.
FECHA_CORTE_TEST = "2025-10-01"
# Número de bloques temporales que se usarán para validar el desarrollo.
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

# Nombre de la columna que el modelo debe aprender a predecir.
COLUMNA_OBJETIVO = "consumo_kwh"
# Columna con la fecha de cada observación; se usa para ordenar y separar en el tiempo.
COLUMNA_TEMPORAL = "fecha"

# Columnas que el CSV debe contener. Si falta alguna o aparece una inesperada,
# la auditoría detendrá el programa para evitar trabajar con un archivo distinto.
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
    # Comprueba que el archivo exista antes de intentar leerlo.
    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encuentra el CSV en: {ruta_csv}")

    # Lee el CSV y lo guarda en una tabla de pandas llamada DataFrame.
    df = pd.read_csv(ruta_csv)

    # Compara las columnas reales con las obligatorias.
    faltantes = COLUMNAS_ESENCIALES - set(df.columns)
    sobrantes = set(df.columns) - COLUMNAS_ESENCIALES
    # Exige que el esquema coincida exactamente con el esperado.
    if faltantes or sobrantes:
        raise ValueError(
            f"Esquema inesperado. Faltan: {sorted(faltantes)} | Sobran: {sorted(sobrantes)}"
        )

    # Convierte la fecha de texto a un tipo de fecha que pandas puede ordenar y comparar.
    df[COLUMNA_TEMPORAL] = pd.to_datetime(df[COLUMNA_TEMPORAL], format="%Y-%m-%d")
    # Ordena por fecha y edificio; así las filas quedan en orden temporal estable.
    df = df.sort_values([COLUMNA_TEMPORAL, "id_edificio"]).reset_index(drop=True)

    # Imprime el propósito y las condiciones del experimento para dejar constancia.
    print("=== 1. METADATOS DEL EXPERIMENTO ===")
    for clave, valor in METADATOS_ESTUDIO.items():
        print(f"- {clave}: {valor}")

    # Resume el tamaño, el periodo y cuántos edificios aparecen.
    print("\n=== 2. AUDITORÍA ESTRUCTURAL DEL ARCHIVO ===")
    print(f"Filas totales: {len(df):,} | Columnas: {df.shape[1]}")
    print(f"Rango de fechas: {df[COLUMNA_TEMPORAL].min().date()} a {df[COLUMNA_TEMPORAL].max().date()}")
    print(f"Edificios únicos: {df['id_edificio'].nunique()}")
    print("\nAusencias por columna (dataset completo antes de particionar):")
    # Cuenta los valores vacíos de cada columna y solo muestra las columnas con ausencias.
    nulos = df.isna().sum()
    print(nulos[nulos > 0].to_string())

    # Devuelve la tabla ya leída, validada y ordenada.
    return df


# ---------------------------------------------------------------------
# 3. EXCLUSIONES Y MOTIVO (DISPONIBILIDAD A LAS 20:00 Y PRIVACIDAD)
# ---------------------------------------------------------------------

# Variables que se excluyen de las entradas y la razón de cada exclusión.
# Algunas se apartan por no estar disponibles a la hora de predecir y otras por privacidad.
EXCLUSIONES_CON_MOTIVO = {
    "consumo_kwh": "Variable objetivo (y); se registra a las 23:59 de la jornada objetivo.",
    "temp_real_media": "Fuga de información: se registra al finalizar la jornada objetivo; no existe a las 20:00 del día anterior.",
    "consumo_semana_kwh": "Fuga de información: suma la semana natural completa (lunes a domingo), incluyendo el día objetivo y posteriores.",
    "email_responsable": "Privacidad / minimización de datos: dato personal identificativo innecesario para predecir demanda.",
    "referencia_catastral": "Identificador catastral redundante con id_edificio e innecesario para generalizar.",
    "id_registro": "Identificador técnico de consolidación de fila sin señal predictiva.",
    "fecha": "Variable de control temporal para ordenar y particionar (no entra como texto crudo al estimador).",
    "consumo_dia_anterior_kwh": "Variable que choca y supera el límite de hora diario a las 20:00.",
}

# Variables que sí se entregarán al modelo como información de entrada (X).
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
    # Une las entradas y las excluidas: entre ambas listas deben cubrir todas las columnas.
    clasificadas = set(COLUMNAS_ENTRADAS) | set(EXCLUSIONES_CON_MOTIVO.keys())
    # Si la unión no coincide con el esquema, alguna variable quedó sin decidir.
    if clasificadas != COLUMNAS_ESENCIALES:
        raise AssertionError("Existen columnas sin clasificar entre entradas y exclusiones.")

    # Muestra qué variables se conservan como entradas y cuáles se apartan.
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
    # Convierte el texto de corte en una fecha comparable con la columna fecha.
    corte = pd.Timestamp(fecha_corte)
    # Las filas anteriores al corte se usan para desarrollar y validar modelos.
    df_desarrollo = df[df[COLUMNA_TEMPORAL] < corte].copy().reset_index(drop=True)
    # Las filas desde el corte en adelante quedan reservadas para la prueba final.
    df_test = df[df[COLUMNA_TEMPORAL] >= corte].copy().reset_index(drop=True)

    # Informa del criterio y del contenido de cada parte sin calcular métricas sobre test.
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
    # Devuelve las dos tablas separadas; test se conserva aparte.
    return df_desarrollo, df_test


# ---------------------------------------------------------------------
# 5. PREPROCESAMIENTO Y VALIDACIÓN TEMPORAL EN DESARROLLO
# ---------------------------------------------------------------------

def construir_preprocesador() -> ColumnTransformer:
    # Agrupa las columnas numéricas. Este grupo recibirá mediana, indicador de ausencia y escalado.
    cols_numericas = [
        "superficie_m2",
        "ocupacion_prevista_pct",
        "temp_prevista_max",
        "temp_prevista_min",
        "consumo_hace_7_dias_kwh",
    ]
    # Estas categorías no tienen un orden: por ejemplo, un edificio no es “mayor” que otro.
    cols_nominales = ["id_edificio", "dia_semana", "tipo_edificio"]
    # La certificación sí tiene un orden conocido: A es mejor que B, y así sucesivamente hasta G.
    cols_ordinales = ["certificacion_energetica"]
    # festivo representa una categoría de dos opciones (festivo/no festivo).
    cols_binarias = ["festivo"]

    # Define el tratamiento de las variables numéricas, en el orden en que se aplicará.
    pipe_numerico = Pipeline(
        steps=[
            # Sustituye cada valor ausente por la mediana de esa columna,
            # calculada solo con las filas de entrenamiento del pliegue actual.
            ("imputador", SimpleImputer(strategy="median", add_indicator=True)),
            # Centra los valores alrededor de 0 y los ajusta a una escala comparable.
            ("escalador", StandardScaler()),
        ]
    )

    # Define el tratamiento de las categorías que no tienen un orden natural.
    pipe_nominal = Pipeline(
        steps=[
            # En vez de perder filas, identifica los valores ausentes con esta etiqueta.
            ("imputador", SimpleImputer(strategy="constant", fill_value="No registrado")),
            # Crea una columna 0/1 por categoría; categorías nuevas en validación se ignoran.
            ("codificador", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    # Define el tratamiento de la certificación, que sí tiene un orden de A a G.
    pipe_ordinal = Pipeline(
        steps=[
            # Rellena certificaciones vacías con una etiqueta explícita.
            ("imputador", SimpleImputer(strategy="constant", fill_value="Desconocida")),
            (
                "codificador",
                OrdinalEncoder(
                    # Fija la correspondencia: A=0, B=1, ..., G=6.
                    categories=[["A", "B", "C", "D", "E", "F", "G"]],
                    # Si llega una categoría que no está en esa lista, no da error.
                    handle_unknown="use_encoded_value",
                    # La representa con -1 para distinguirla de A-G.
                    unknown_value=-1,
                ),
            ),
            # Escala los códigos numéricos para que tengan una magnitud comparable.
            ("escalador", StandardScaler()),
        ]
    )

    # Define el tratamiento de festivo; al ser 0/1 o una categoría binaria,
    # solo se necesita completar los valores ausentes.
    pipe_binario = Pipeline(
        steps=[
            # Sustituye un dato vacío por la opción más frecuente en entrenamiento.
            ("imputador", SimpleImputer(strategy="most_frequent")),
        ]
    )

    # Combina los tratamientos anteriores en un único preprocesador.
    return ColumnTransformer(
        transformers=[
            # Aplica el pipeline numérico exclusivamente a estas columnas.
            ("numericas", pipe_numerico, cols_numericas),
            # Aplica one-hot a edificio, día de semana y tipo de edificio.
            ("nominales", pipe_nominal, cols_nominales),
            # Aplica la codificación ordenada a la certificación energética.
            ("ordinal", pipe_ordinal, cols_ordinales),
            # Imputa la columna festivo sin cambiar su representación.
            ("binarias", pipe_binario, cols_binarias),
        ],
        # Descarta cualquier columna que no figure en uno de los grupos anteriores.
        remainder="drop",
    )


def generar_pliegues_temporales(
    df_desarrollo: pd.DataFrame, n_splits: int = N_PLIEGUES_VALIDACION
) -> list[tuple[np.ndarray, np.ndarray]]:
    # Usa fechas únicas para que todos los edificios de un mismo día queden juntos.
    fechas_unicas = np.sort(df_desarrollo[COLUMNA_TEMPORAL].unique())
    # Prepara una validación de avance temporal con el número de divisiones solicitado.
    tscv = TimeSeriesSplit(n_splits=n_splits)

    # Aquí se guardarán los índices de filas de entrenamiento y validación de cada bloque.
    pliegues = []
    # Cada iteración devuelve posiciones de fechas, no todavía posiciones de filas.
    for idx_f_train, idx_f_val in tscv.split(fechas_unicas):
        # Traduce las posiciones a las fechas correspondientes.
        fechas_train = set(fechas_unicas[idx_f_train])
        fechas_val = set(fechas_unicas[idx_f_val])

        # Busca todas las filas cuyos días pertenecen al entrenamiento o a validación.
        idx_train = df_desarrollo.index[df_desarrollo[COLUMNA_TEMPORAL].isin(fechas_train)].to_numpy()
        idx_val = df_desarrollo.index[df_desarrollo[COLUMNA_TEMPORAL].isin(fechas_val)].to_numpy()
        # Guarda el par de índices para que cross_validate pueda reutilizarlo.
        pliegues.append((idx_train, idx_val))

    # Devuelve todos los pliegues temporales ya expresados como índices de filas.
    return pliegues


def validar_en_desarrollo(
    df_desarrollo: pd.DataFrame, n_splits: int = N_PLIEGUES_VALIDACION
) -> dict[str, np.ndarray]:
    # X contiene solo las variables de entrada elegidas en la auditoría.
    X_dev = df_desarrollo[COLUMNAS_ENTRADAS]
    # y contiene la respuesta correcta que intentará predecir el modelo.
    y_dev = df_desarrollo[COLUMNA_OBJETIVO]

    # Construye los índices para validar siempre con fechas posteriores al entrenamiento.
    pliegues = generar_pliegues_temporales(df_desarrollo, n_splits=n_splits)

    # Muestra el intervalo temporal y número de filas de entrenamiento de cada bloque.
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

    # Baseline: predice siempre la mediana del consumo observado en su entrenamiento.
    # Es un punto de comparación sencillo, no un modelo que use las entradas.
    pipeline_baseline = Pipeline(
        steps=[
            ("preprocesador", construir_preprocesador()),
            ("modelo", DummyRegressor(strategy="median")),
        ]
    )

    # Modelo evaluado: primero prepara las entradas y después ajusta una regresión Ridge.
    pipeline_ridge = Pipeline(
        steps=[
            ("preprocesador", construir_preprocesador()),
            ("modelo", Ridge(alpha=1.0)),
        ]
    )

    # Evalúa el baseline en cada pliegue con el error absoluto medio.
    # sklearn expresa los errores como negativos porque su convención es maximizar puntuaciones.
    res_base = cross_validate(
        pipeline_baseline,
        X_dev,
        y_dev,
        cv=pliegues,
        scoring="neg_mean_absolute_error",
        return_train_score=False,
    )
    # Repite la evaluación con Ridge y los mismos pliegues para comparar justamente.
    res_modelo = cross_validate(
        pipeline_ridge,
        X_dev,
        y_dev,
        cv=pliegues,
        scoring="neg_mean_absolute_error",
        return_train_score=False,
    )

    # Cambia el signo de las puntuaciones para mostrar el MAE como error positivo en kWh.
    mae_base = -res_base["test_score"]
    mae_modelo = -res_modelo["test_score"]

    # Imprime una tabla con nombres claros de columna para comparar ambos modelos por pliegue.
    print("\nTabla comparativa de validación (error medio MAE en kWh; menor es mejor):")
    encabezado = (
        f"{'Pliegue':<9} | {'Periodo validación':<24} | {'Filas train':>11} | "
        f"{'MAE Baseline (Mediana)':>22} | {'MAE Modelo Ridge':>16} | {'Reducción error':>20}"
    )
    print(encabezado)
    print("-" * len(encabezado))

    for i, ((idx_tr, idx_va), mb, mm) in enumerate(zip(pliegues, mae_base, mae_modelo), start=1):
        f_va_ini = df_desarrollo.loc[idx_va, COLUMNA_TEMPORAL].min().date()
        f_va_fin = df_desarrollo.loc[idx_va, COLUMNA_TEMPORAL].max().date()
        periodo = f"{f_va_ini} a {f_va_fin}"
        mejora = mb - mm
        pct_mejora = (mejora / mb) * 100
        print(
            f"{f'Pliegue {i}':<9} | {periodo:<24} | {len(idx_tr):>11,} | "
            f"{mb:>18.2f} kWh | {mm:>12.2f} kWh | {mejora:>+9.2f} kWh ({pct_mejora:4.1f}%)"
        )

    print("-" * len(encabezado))
    mejora_media = mae_base.mean() - mae_modelo.mean()
    pct_media = (mejora_media / mae_base.mean()) * 100
    print(
        f"{'Media':<9} | {'Promedio 5 pliegues':<24} | {'—':>11} | "
        f"{mae_base.mean():>18.2f} kWh | {mae_modelo.mean():>12.2f} kWh | {mejora_media:>+9.2f} kWh ({pct_media:4.1f}%)"
    )

    # Resume la media, desviación típica y rango de errores entre pliegues.
    print("\nResumen de dispersión en validación:")
    print(
        f"  * MAE Baseline (DummyRegressor - mediana): media = {mae_base.mean():.2f} kWh | "
        f"std (ddof=0) = {mae_base.std():.2f} kWh | rango = [{mae_base.min():.2f}, {mae_base.max():.2f}]"
    )
    print(
        f"  * MAE Modelo Ridge (alpha=1.0):            media = {mae_modelo.mean():.2f} kWh | "
        f"std (ddof=0) = {mae_modelo.std():.2f} kWh | rango = [{mae_modelo.min():.2f}, {mae_modelo.max():.2f}]"
    )

    # Devuelve los errores para que puedan usarse más adelante si hace falta.
    return {"baseline": mae_base, "ridge": mae_modelo}


# ---------------------------------------------------------------------
# 6. CIERRE DE DECISIONES Y CONSULTA ÚNICA DEL CONJUNTO DE PRUEBA (TEST)
# ---------------------------------------------------------------------

# Esta función hace la evaluación final: entrena los dos pipelines con todo desarrollo
# y calcula una sola vez sus errores en el periodo de test que se había reservado.
def evaluar_test_final(
    # Datos anteriores a la fecha de corte; se usan para ajustar el preprocesamiento y los modelos.
    df_desarrollo: pd.DataFrame,
    # Datos desde la fecha de corte en adelante; se usan únicamente para la evaluación final.
    df_test: pd.DataFrame,
    # Errores Ridge obtenidos antes en validación temporal, para dar contexto al resultado final.
    mae_val_ridge: np.ndarray,
) -> dict[str, float]:
    # X_dev son las entradas del conjunto de desarrollo, con las columnas ya seleccionadas.
    X_dev = df_desarrollo[COLUMNAS_ENTRADAS]
    # y_dev contiene los consumos reales que el modelo aprenderá a predecir.
    y_dev = df_desarrollo[COLUMNA_OBJETIVO]

    # X_test contiene las mismas entradas, pero para el periodo reservado.
    X_test = df_test[COLUMNAS_ENTRADAS]
    # y_test son los consumos reales del periodo reservado; se compararán con las predicciones.
    y_test = df_test[COLUMNA_OBJETIVO]

    # Crea un pipeline nuevo para el baseline; todavía no se ha ajustado con ningún dato.
    pipeline_baseline_final = Pipeline(
        steps=[
            # Al ajustarse, este paso aprende imputaciones/codificaciones solo de desarrollo.
            ("preprocesador", construir_preprocesador()),
            # El baseline predice siempre la mediana de consumos de su conjunto de ajuste.
            ("modelo", DummyRegressor(strategy="median")),
        ]
    )
    # Crea otro pipeline nuevo para Ridge, usando la misma preparación de variables.
    pipeline_ridge_final = Pipeline(
        steps=[
            # Cada transformación se aprende de desarrollo cuando se llama a fit.
            ("preprocesador", construir_preprocesador()),
            # Regresión Ridge limita coeficientes para reducir el sobreajuste.
            ("modelo", Ridge(alpha=1.0)),
        ]
    )

    # Ajusta ambos pipelines con todos los datos de desarrollo.
    # El conjunto test no interviene en este aprendizaje.
    pipeline_baseline_final.fit(X_dev, y_dev)
    pipeline_ridge_final.fit(X_dev, y_dev)

    # Genera las predicciones sobre test. Esta es la consulta final del conjunto reservado.
    pred_base_test = pipeline_baseline_final.predict(X_test)
    pred_ridge_test = pipeline_ridge_final.predict(X_test)

    # Calcula el error absoluto medio: promedio de cuánto se alejan las predicciones reales,
    # expresado en kWh. float convierte el resultado de NumPy en un número estándar de Python.
    mae_test_base = float(mean_absolute_error(y_test, pred_base_test))
    mae_test_ridge = float(mean_absolute_error(y_test, pred_ridge_test))
    # Cuánto mejora Ridge respecto al baseline; positivo significa que Ridge tuvo menos error.
    mejora_test = mae_test_base - mae_test_ridge
    pct_test = (mejora_test / mae_test_base) * 100

    # Muestra los resultados finales y recuerda que no se deben reajustar decisiones al verlos.
    print("\n=== 6. CONSULTA FINAL ÚNICA SOBRE TEST (2025-10-01 a 2025-12-31) ===")
    print("Estado del flujo: decisiones congeladas; sin reajustes posteriores.")
    print(f"  * MAE Baseline (DummyRegressor - mediana) en test: {mae_test_base:.2f} kWh")
    print(f"  * MAE Modelo Ridge (alpha=1.0) en test:            {mae_test_ridge:.2f} kWh")
    print(f"  * Reducción de error frente al baseline en test:   {mejora_test:+.2f} kWh ({pct_test:.1f}%)")
    print(
        f"  * Referencia validación (Modelo Ridge):            media = {mae_val_ridge.mean():.2f} kWh | "
        f"rango = [{mae_val_ridge.min():.2f}, {mae_val_ridge.max():.2f}] kWh"
    )

    # Devuelve las métricas finales por si otra parte del programa quiere guardarlas o usarlas.
    return {
        "mae_test_baseline": mae_test_base,
        "mae_test_ridge": mae_test_ridge,
    }


# ---------------------------------------------------------------------
# EJECUCIÓN PRINCIPAL
# ---------------------------------------------------------------------

def main() -> None:
    # Carga y revisa el CSV antes de hacer cualquier evaluación.
    df = cargar_y_auditar(CSV_POR_DEFECTO)
    # Comprueba que todas las columnas estén clasificadas como entrada o exclusión.
    verificar_auditoria_columnas()
    # Aparta el periodo final de prueba y conserva para el trabajo solo desarrollo.
    df_desarrollo, df_test = reservar_test(df, FECHA_CORTE_TEST)

    # Prepara X (entradas) e y (objetivo) de desarrollo; aún no prepara ni usa test.
    X_dev = df_desarrollo[COLUMNAS_ENTRADAS]
    y_dev = df_desarrollo[COLUMNA_OBJETIVO]
    # Informa de las dimensiones para confirmar el tamaño de las matrices de desarrollo.
    print(f"\nMatrices de desarrollo listas -> X_dev: {X_dev.shape} | y_dev: {y_dev.shape}")

    # Ejecuta la comparación entre baseline y Ridge usando validación temporal.
    resultados_val = validar_en_desarrollo(df_desarrollo, n_splits=N_PLIEGUES_VALIDACION)
    # Consulta el conjunto de prueba una única vez al cierre.
    evaluar_test_final(df_desarrollo, df_test, resultados_val["ridge"])


# Esta condición hace que main se ejecute al lanzar este archivo directamente,
# pero no cuando otro archivo lo importa como módulo.
if __name__ == "__main__":
    # Arranca el flujo completo del experimento.
    main()