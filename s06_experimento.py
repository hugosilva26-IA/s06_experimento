# DECLARACIÓN DE USO DE IA
# Herramienta: Gemini
# Para qué la usamos: Adaptar el flujo del cuaderno de clase (Atiende+) al caso de Brisa Gestión Energética, revisar la auditoría de disponibilidad a las 20:00 y ajustar el código a las herramientas vistas en clase y en los apuntes.
# Qué cambiamos o rechazamos, y por qué: Sustituimos herramientas externas al temario (pathlib, argparse, particiones manuales por fechas únicas y métricas importadas) por el flujo del cuaderno con TimeSeriesSplit, clone() y cálculo directo del MAE; excluimos las columnas posteriores a las 20:00 (incluido consumo_dia_anterior_kwh) para evitar fuga de información.

import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.base import clone


# ---------------------------------------------------------------------
# 1. CONFIGURACIÓN Y ALCANCE DEL EXPERIMENTO
# ---------------------------------------------------------------------

# Ruta relativa configurable para ejecutar el script sin rutas absolutas ni alterar el origen
RUTA_CSV = "consumo_edificios_brisa.csv"

# Semilla fija por protocolo de reproducibilidad
SEMILLA = 42

# Variable objetivo y criterio temporal de reserva final (último trimestre de 2025)
OBJETIVO = "consumo_kwh"
CORTE_TEST = pd.Timestamp("2025-10-01")
N_PLIEGUES = 5

print("=== 1. CONTRATO PREDICTIVO Y CONFIGURACIÓN ===")
print("Propósito: anticipar el consumo eléctrico diario (kWh) de cada edificio para la jornada siguiente.")
print("Unidad de análisis: un edificio en un día concreto (id_edificio + fecha).")
print("Momento de predicción: a las 20:00 del día anterior (t-1) para planificar el día t.")
print("Decisión operativa: planificación diaria de climatización y compra de energía.")
print(f"Corte temporal para test: fecha >= {CORTE_TEST.date()} | Pliegues en desarrollo: {N_PLIEGUES}")


# ---------------------------------------------------------------------
# 2. CARGA Y AUDITORÍA ESTRUCTURAL BÁSICA (ANTES DE SEPARAR TEST)
# ---------------------------------------------------------------------

# Las fechas se leen como datetime para ordenar y cortar en el tiempo; los códigos, como texto
datos = pd.read_csv(
    RUTA_CSV,
    parse_dates=["fecha"],
    dtype={"id_registro": str, "id_edificio": str},
)

print("\n=== 2. AUDITORÍA ESTRUCTURAL DEL ARCHIVO ===")
print("Dimensiones (filas, columnas):", datos.shape)
print("Periodo cubierto:", datos["fecha"].min().date(), "a", datos["fecha"].max().date())
print("Edificios únicos:", datos["id_edificio"].nunique())
print("Filas duplicadas exactas:", datos.duplicated().sum())
print("¿id_registro es único?:", datos["id_registro"].is_unique)

print("\nTipos de columnas:")
print(datos.dtypes)

print("\nNúmero de ausencias por columna (archivo completo):")
print(datos.isna().sum())

print("\nProporción de ausencias por columna (archivo completo):")
print(datos.isna().mean().sort_values(ascending=False).round(3))


# ---------------------------------------------------------------------
# 3. AUDITORÍA DE VARIABLES Y EXCLUSIONES CON SU MOTIVO
# ---------------------------------------------------------------------

# Se excluyen variables posteriores a las 20:00 del día anterior, datos personales,
# identificadores innecesarios, la fecha de control y el propio objetivo.
EXCLUSIONES = {
    "consumo_kwh": "Variable objetivo (y); se cierra a las 23:59 del día objetivo.",
    "temp_real_media": "Fuga de información: se registra al terminar el día objetivo.",
    "consumo_semana_kwh": "Fuga de información: suma la semana natural completa (lunes a domingo), incluye el día objetivo y posteriores.",
    "consumo_dia_anterior_kwh": "Fuga de información (caso dudoso): se cierra a las 23:59 del día anterior, casi 4 horas después de predecir a las 20:00.",
    "email_responsable": "Privacidad y minimización: dato personal identificativo innecesario para anticipar el consumo.",
    "referencia_catastral": "Identificador inmobiliario innecesario y redundante con id_edificio.",
    "id_registro": "Identificador técnico de fila sin señal predictiva; solo se usa para auditar unicidad y frontera.",
    "fecha": "Variable temporal de control para ordenar y particionar; no entra en X.",
}

# Columnas autorizadas en X (todas disponibles antes de las 20:00 del día anterior)
NUMERICAS = [
    "superficie_m2",
    "ocupacion_prevista_pct",
    "temp_prevista_max",
    "temp_prevista_min",
    "consumo_hace_7_dias_kwh",
]
NOMINALES = ["id_edificio", "dia_semana", "tipo_edificio"]
ORDINAL = ["certificacion_energetica"]
BINARIAS = ["festivo"]

COLUMNAS_X = NUMERICAS + NOMINALES + ORDINAL + BINARIAS
EXCLUIDAS = list(EXCLUSIONES.keys())

# Comprobación de que ninguna columna queda sin clasificar ni aparece en ambas listas
assert not set(COLUMNAS_X) & set(EXCLUIDAS), "¡Una columna excluida está en X!"
assert (set(COLUMNAS_X) | set(EXCLUIDAS)) == set(datos.columns), "¡Faltan columnas por clasificar!"

print("\n=== 3. EXCLUSIONES Y ENTRADAS AUTORIZADAS (20:00 DEL DÍA ANTERIOR) ===")
print(f"Columnas en X ({len(COLUMNAS_X)}):", COLUMNAS_X)
print(f"\nColumnas excluidas ({len(EXCLUIDAS)}):")
for col, motivo in EXCLUSIONES.items():
    print(f"  - {col}: {motivo}")


# ---------------------------------------------------------------------
# 4. RESERVA DEL CONJUNTO DE PRUEBA (TEST) Y COMPROBACIÓN DE FRONTERA
# ---------------------------------------------------------------------

# Se reserva el bloque temporal más reciente para imitar el uso futuro sobre días posteriores
desarrollo = datos[datos["fecha"] < CORTE_TEST].copy()
test = datos[datos["fecha"] >= CORTE_TEST].copy()

print("\n=== 4. RESERVA DE TEST (CERRADO HASTA EL CIERRE FINAL) ===")
print(
    f"Desarrollo: {len(desarrollo)} filas ({len(desarrollo) / len(datos):.1%}) | "
    f"{desarrollo['fecha'].min().date()} a {desarrollo['fecha'].max().date()} | "
    f"{desarrollo['id_edificio'].nunique()} edificios"
)
print(
    f"Test:       {len(test)} filas ({len(test) / len(datos):.1%}) | "
    f"{test['fecha'].min().date()} a {test['fecha'].max().date()} | "
    f"{test['id_edificio'].nunique()} edificios"
)
print("Registros de test presentes en desarrollo:", test["id_registro"].isin(desarrollo["id_registro"]).sum())

# Comprobación de que desarrollo termina estrictamente antes de que empiece test
assert desarrollo["fecha"].max() < test["fecha"].min(), "¡Solapamiento temporal entre desarrollo y test!"


# ---------------------------------------------------------------------
# 5. EXPLORACIÓN EN DESARROLLO, PREPROCESADOR Y PIPELINE
# ---------------------------------------------------------------------

# Cualquier análisis para decidir la preparación se realiza solo sobre desarrollo (sin tocar test)
print("\n=== 5. ANÁLISIS EN DESARROLLO Y CONSTRUCCIÓN DEL PIPELINE ===")
print("\nResumen numérico en desarrollo:")
print(desarrollo[NUMERICAS + [OBJETIVO]].describe().round(2))

print("\nProporción de ausencias en desarrollo (entradas X):")
print(desarrollo[COLUMNAS_X].isna().mean().sort_values(ascending=False).round(3))

print("\nDistribución de certificacion_energetica en desarrollo:")
print(desarrollo["certificacion_energetica"].value_counts(dropna=False))

# Orden cronológico obligatorio antes de aplicar TimeSeriesSplit
desarrollo_ordenado = desarrollo.sort_values(["fecha", "id_edificio"])
X_ordenado = desarrollo_ordenado[COLUMNAS_X]
y_ordenado = desarrollo_ordenado[OBJETIVO]

# Numéricas: mediana (robusta frente a extremos) con indicador de ausencia + estandarización para Ridge
pipe_numericas = Pipeline([
    ("imputador", SimpleImputer(strategy="median", add_indicator=True)),
    ("escalador", StandardScaler()),
])

# Nominales sin orden natural: categoría explícita para ausencias + one-hot ignorando categorías nuevas
pipe_nominales = Pipeline([
    ("imputador", SimpleImputer(strategy="constant", fill_value="No registrado")),
    ("codificador", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

# Certificación energética: conserva el orden real A -> G; valor más frecuente si falta y -1 si llega una categoría nueva
pipe_ordinal = Pipeline([
    ("imputador", SimpleImputer(strategy="most_frequent")),
    ("codificador", OrdinalEncoder(
        categories=[["A", "B", "C", "D", "E", "F", "G"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )),
    ("escalador", StandardScaler()),
])

# Binaria 0/1: solo se imputan eventuales huecos con la categoría más frecuente
pipe_binarias = Pipeline([
    ("imputador", SimpleImputer(strategy="most_frequent")),
])

# remainder="drop" garantiza que ninguna columna fuera de las declaradas pase al estimador
preprocesador = ColumnTransformer([
    ("numericas", pipe_numericas, NUMERICAS),
    ("nominales", pipe_nominales, NOMINALES),
    ("ordinal", pipe_ordinal, ORDINAL),
    ("binarias", pipe_binarias, BINARIAS),
], remainder="drop")

# Validación temporal con ventana creciente: siempre se entrena con el pasado y se evalúa en el futuro
temporal = TimeSeriesSplit(n_splits=N_PLIEGUES)

# Comprobación del preprocesador antes de modelar, ajustando SOLO con el entrenamiento del primer pliegue
ent_0, val_0 = next(temporal.split(X_ordenado))
preprocesador_prueba = clone(preprocesador).fit(X_ordenado.iloc[ent_0])
X_ent_0_t = preprocesador_prueba.transform(X_ordenado.iloc[ent_0])
X_val_0_t = preprocesador_prueba.transform(X_ordenado.iloc[val_0])

print("\nComprobación del preprocesador (ajustado solo en entrenamiento del pliegue 1):")
print("  Forma entrenamiento transformado:", X_ent_0_t.shape)
print("  Forma validación transformada:   ", X_val_0_t.shape)
print("  Huecos tras transformar val:     ", np.isnan(X_val_0_t).sum())
print("  Total columnas de salida:        ", len(preprocesador_prueba.get_feature_names_out()))

# Comprobación ante categorías no vistas en entrenamiento (edificio nuevo, tipo nuevo, certificación desconocida)
caso_nuevo = X_ordenado.iloc[val_0].head(1).copy()
caso_nuevo["id_edificio"] = "E999"
caso_nuevo["tipo_edificio"] = "hotel"
caso_nuevo["certificacion_energetica"] = "Desconocida"
print("  Forma al transformar caso nuevo: ", preprocesador_prueba.transform(caso_nuevo).shape)

# Estimador suministrado (Ridge) y referencia (DummyRegressor con mediana), ambos con preprocesador clonado
procedimiento = Pipeline([
    ("preprocesador", clone(preprocesador)),
    ("estimador", Ridge(alpha=1.0)),
])

baseline = Pipeline([
    ("preprocesador", clone(preprocesador)),
    ("estimador", DummyRegressor(strategy="median")),
])


# ---------------------------------------------------------------------
# 6. VALIDACIÓN TEMPORAL EN DESARROLLO FRENTE AL BASELINE
# ---------------------------------------------------------------------

print(f"\n=== 6. VALIDACIÓN TEMPORAL EN DESARROLLO ({N_PLIEGUES} PLIEGUES) ===")
fechas_ord = desarrollo_ordenado["fecha"]

pliegue = 1
for ent, val in temporal.split(X_ordenado):
    print(
        f"Pliegue {pliegue}: "
        f"train [{fechas_ord.iloc[ent].min().date()} a {fechas_ord.iloc[ent].max().date()}] ({len(ent)} filas) | "
        f"val [{fechas_ord.iloc[val].min().date()} a {fechas_ord.iloc[val].max().date()}] ({len(val)} filas)"
    )
    pliegue = pliegue + 1

# cross_validate ajusta el pipeline completo dentro de cada pliegue para evitar fugas
res_procedimiento = cross_validate(
    procedimiento,
    X_ordenado,
    y_ordenado,
    cv=temporal,
    scoring="neg_mean_absolute_error",
)
res_baseline = cross_validate(
    baseline,
    X_ordenado,
    y_ordenado,
    cv=temporal,
    scoring="neg_mean_absolute_error",
)

# Se invierte el signo para expresar el error absoluto medio (MAE) en kWh positivos
mae_procedimiento = -res_procedimiento["test_score"]
mae_baseline = -res_baseline["test_score"]
diferencia = mae_baseline - mae_procedimiento

print("\nResultados por pliegue (MAE en kWh; menor es mejor):")
for i in range(N_PLIEGUES):
    pct = (diferencia[i] / mae_baseline[i]) * 100
    print(
        f"  Pliegue {i + 1}: "
        f"Baseline = {mae_baseline[i]:.2f} kWh | "
        f"Ridge = {mae_procedimiento[i]:.2f} kWh | "
        f"Mejora = {diferencia[i]:+.2f} kWh ({pct:.1f}%)"
    )

mejora_media = mae_baseline.mean() - mae_procedimiento.mean()
pct_media = (mejora_media / mae_baseline.mean()) * 100

print("\nResumen de validación (media, dispersión y rango):")
print(
    f"  Baseline (DummyRegressor mediana): "
    f"media = {mae_baseline.mean():.2f} kWh | "
    f"desviación = {mae_baseline.std():.2f} kWh | "
    f"rango = [{mae_baseline.min():.2f}, {mae_baseline.max():.2f}] kWh"
)
print(
    f"  Modelo Ridge (alpha=1.0):          "
    f"media = {mae_procedimiento.mean():.2f} kWh | "
    f"desviación = {mae_procedimiento.std():.2f} kWh | "
    f"rango = [{mae_procedimiento.min():.2f}, {mae_procedimiento.max():.2f}] kWh"
)
print(f"  Mejora media frente al baseline:   {mejora_media:+.2f} kWh ({pct_media:.1f}%)")


# ---------------------------------------------------------------------
# 7. CIERRE DE DECISIONES Y CONSULTA ÚNICA DEL CONJUNTO DE PRUEBA (TEST)
# ---------------------------------------------------------------------

# A partir de este punto las decisiones quedan congeladas: no se ajustan variables ni pasos tras ver test
X_desarrollo = desarrollo_ordenado[COLUMNAS_X]
y_desarrollo = desarrollo_ordenado[OBJETIVO]

X_test = test[COLUMNAS_X]
y_test = test[OBJETIVO]

# Reajuste final sobre todo desarrollo con copias limpias de ambos pipelines
procedimiento_final = clone(procedimiento).fit(X_desarrollo, y_desarrollo)
baseline_final = clone(baseline).fit(X_desarrollo, y_desarrollo)

# Consulta única sobre el periodo reservado
pred_procedimiento_test = procedimiento_final.predict(X_test)
pred_baseline_test = baseline_final.predict(X_test)

# Cálculo directo del MAE en kWh: media del error absoluto
mae_test_procedimiento = np.abs(y_test - pred_procedimiento_test).mean()
mae_test_baseline = np.abs(y_test - pred_baseline_test).mean()
mejora_test = mae_test_baseline - mae_test_procedimiento
pct_test = (mejora_test / mae_test_baseline) * 100

print("\n=== 7. CIERRE Y CONSULTA ÚNICA EN TEST ===")
print("Decisiones cerradas: entradas X, exclusiones, preprocesador, TimeSeriesSplit(5), Ridge(alpha=1.0), baseline mediana y MAE.")
print(f"  MAE Baseline en test:            {mae_test_baseline:.2f} kWh")
print(f"  MAE Modelo Ridge en test:        {mae_test_procedimiento:.2f} kWh")
print(f"  Mejora frente al baseline:       {mejora_test:+.2f} kWh ({pct_test:.1f}%)")
print(
    f"  Referencia en validación Ridge:  "
    f"media = {mae_procedimiento.mean():.2f} kWh | "
    f"rango = [{mae_procedimiento.min():.2f}, {mae_procedimiento.max():.2f}] kWh"
)