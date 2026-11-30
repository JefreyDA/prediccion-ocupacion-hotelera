"""
GRUPO 5 - Predicción del % de ocupación de habitaciones (TNOH) del mes siguiente
por segmento hotelero (departamento x clase x categoría).
SI709 Business Predictive Analytics - Aplicación Streamlit

Esta app NO reentrena el modelo: consume los archivos que exporta el notebook
(sección 11) en la carpeta `salidas-hito2/`:
    modelo_tnoh.joblib, pronostico_siguiente_mes.csv, predicciones_test.csv,
    metricas_cv.csv, metricas_baselines_cv.csv, metricas_mes_cv.csv,
    metricas_test.csv, metricas_test_por_nivel.csv
Para la página de Exploración se necesitan además los CSV originales de MINCETUR.
"""
import os
import glob
import io
import streamlit as st
import sys
import importlib.util

print("Python:", sys.executable)
print("Joblib:", importlib.util.find_spec("joblib"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# ----------------------------------------------------------------------------
# Configuración
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Ocupación hotelera t+1", page_icon="🏨", layout="wide",
                   initial_sidebar_state="expanded")

SEG = ["DEPARTAMENTO", "DESCRIPCIÓN CLASE", "DESCRIPCIÓN CATEGORÍA"]
FECHA_CORTE_TEST = pd.Timestamp("2024-01-01")   # misma partición única del notebook
COVID_INI, COVID_FIN = pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-01")

ARCHIVOS = ["modelo_tnoh.joblib", "pronostico_siguiente_mes.csv", "predicciones_test.csv",
            "metricas_cv.csv", "metricas_baselines_cv.csv", "metricas_mes_cv.csv",
            "metricas_test.csv", "metricas_test_por_nivel.csv"]

MAPEO_COLUMNAS = {
    "ANIO": "AÑO", "ID_CLASE": "CLASE", "CLASE": "DESCRIPCIÓN CLASE",
    "ID_CATEGORIA": "CATEGORÍA", "CATEGORIA": "DESCRIPCIÓN CATEGORÍA",
    "ID_UBIGEO": "UBIGEO", "NUMERO_ESTABLECIMIENTOS": "NÚMERO DE ESTABLECIMIENTO",
    "NUMERO_HABITACIONES": "NÚMERO DE HABITACIONES", "NUMERO_PLAZAS_CAMA": "NÚMERO DE PLAZAS-CAMA",
    "PORCENTAJE_TNOH": "TNOH EN EL MES(%)", "PORCENTAJE_TNOC": "TNOC EN EL MES(%)",
    "PROMEDIO_PERMANENCIA": "PROM PERMANENCIA(DÍAS)",
    "PROMEDIO_PERMANENCIA_NAC": "PROM PERMANENCIA - NAC (DÍAS)",
    "PROMEDIO_PERMANENCIA_EXT": "PROM PERMANENCIA - EXT (DÍAS)",
    "TOTAL_ARRIBOS": "TOTAL DE ARRIBOS EN EL MES", "TOTAL_ARRIBOS_NAC": "TOTAL DE ARRIBOS MES - NAC",
    "TOTAL_ARRIBOS_EXT": "TOTAL DE ARRIBOS MES - EXT", "TOTAL_PERNOCT": "TOTAL PERNOCT MES",
    "TOTAL_PERNOCT_NAC": "TOTAL PERNOCT MES - NAC (DÍAS)", "TOTAL_PERNOCT_EXT": "TOTAL PERNOCT MES - EXT (DÍAS)",
    "TOTAL_EMPLEO": "TOTAL EMPLEO EN EL MES",
}
COLUMNAS_DECIMALES = ["TNOH EN EL MES(%)", "TNOC EN EL MES(%)", "PROM PERMANENCIA(DÍAS)",
                      "PROM PERMANENCIA - NAC (DÍAS)", "PROM PERMANENCIA - EXT (DÍAS)"]
NOMBRES_MES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


# ----------------------------------------------------------------------------
# Lógica (funciones puras, sin Streamlit)
# ----------------------------------------------------------------------------
def leer_csv_crudo(origen) -> pd.DataFrame:
    """Lee un CSV de MINCETUR (ruta o archivo subido) y homologa el formato 2024-2025."""
    tmp = pd.read_csv(origen, encoding="latin1", sep=";")
    if "ANIO" in tmp.columns:
        tmp = tmp.rename(columns=MAPEO_COLUMNAS)
    for c in COLUMNAS_DECIMALES:
        if c in tmp.columns:
            tmp[c] = tmp[c].astype(str).str.replace(",", ".", regex=False).astype(float)
    return tmp


def preparar_datos(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Reglas determinísticas del notebook (sección 2): columnas redundantes, TNOH/TNOC > 100 -> NaN."""
    df = df_raw.drop(columns=["FECHA_CORTE", "CLASE", "CATEGORÍA", "UBIGEO"], errors="ignore").copy()
    df["PERIODO"] = pd.to_datetime(df["AÑO"].astype(str) + "-" + df["MES"].astype(str) + "-01")
    for c in ["TNOH EN EL MES(%)", "TNOC EN EL MES(%)"]:
        df.loc[df[c] > 100, c] = np.nan
    es_tot = (df["DESCRIPCIÓN CLASE"] == "TODAS CONSOLIDADAS") & (df["DESCRIPCIÓN CATEGORÍA"] == "TODAS CONSOLIDADAS")
    es_det = (df["DESCRIPCIÓN CLASE"] != "TODAS CONSOLIDADAS") & (df["DESCRIPCIÓN CATEGORÍA"] != "TODAS CONSOLIDADAS")
    df["NIVEL"] = np.select([es_tot, es_det], ["TOTAL DEPARTAMENTO", "DETALLE"], "SUBTOTAL")
    return df


def serie_nacional(df: pd.DataFrame) -> pd.Series:
    """TNOH nacional mensual ponderado por habitaciones (filas TOTAL DEPARTAMENTO)."""
    t = df[df["NIVEL"] == "TOTAL DEPARTAMENTO"].dropna(subset=["TNOH EN EL MES(%)"])
    t = t.assign(p=t["TNOH EN EL MES(%)"] * t["NÚMERO DE HABITACIONES"])
    g = t.groupby("PERIODO").agg(p=("p", "sum"), h=("NÚMERO DE HABITACIONES", "sum"))
    s = (g["p"] / g["h"]).asfreq("MS")
    s.name = "TNOH nacional"
    return s


def nivel_demanda(p: float) -> str:
    return "ALTA" if p >= 40 else "MEDIA" if p >= 25 else "BAJA"


def predecir_segmento(paquete: dict, fila: pd.DataFrame, tnoh_t: float) -> float:
    """Réplica de la función `predecir` de la app Gradio del notebook (sección 12)."""
    f = fila.copy()
    f["TNOH_T"] = tnoh_t
    f["TNOH_MEDIA3"] = f[["TNOH_T", "TNOH_T1", "TNOH_T2"]].mean(axis=1)
    f["TNOH_TENDENCIA"] = f["TNOH_T"] - f["TNOH_T1"]
    cols = paquete["cat_cols"] + paquete["num_cols"]
    return float(np.clip(paquete["modelo"].predict(f[cols])[0], 0, 100))


def importancia_variables(paquete: dict) -> pd.Series:
    """Importancia del modelo agregada por variable original (one-hot sumado)."""
    pipe = paquete["modelo"]
    nombres = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["modelo"].feature_importances_, index=nombres)

    def original(n):
        n = n.split("__", 1)[1]
        for c in paquete["cat_cols"]:
            if n.startswith(c + "_"):
                return c
        return n.replace("missingindicator_", "FALTA_")

    return imp.groupby(imp.index.map(original)).sum().sort_values(ascending=False)


# ----------------------------------------------------------------------------
# Carga con caché
# ----------------------------------------------------------------------------
def faltantes(ruta: str):
    return [a for a in ARCHIVOS if not os.path.exists(os.path.join(ruta, a))]


@st.cache_resource(show_spinner="Cargando modelo...")
def cargar_modelo(ruta: str):
    return joblib.load(os.path.join(ruta, "modelo_tnoh.joblib"))


@st.cache_data(show_spinner=False)
def cargar_csv(ruta: str, nombre: str) -> pd.DataFrame:
    fechas = ["PERIODO_OBJ"] if nombre in ("pronostico_siguiente_mes.csv", "predicciones_test.csv") else None
    return pd.read_csv(os.path.join(ruta, nombre), parse_dates=fechas)


@st.cache_data(show_spinner="Leyendo datos de MINCETUR...")
def cargar_datos_carpeta(ruta: str) -> pd.DataFrame:
    archivos = sorted(glob.glob(os.path.join(ruta, "*.csv")))
    return preparar_datos(pd.concat([leer_csv_crudo(a) for a in archivos], ignore_index=True))


def fig_a_st(fig):
    st.pyplot(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Barra lateral
# ----------------------------------------------------------------------------
st.sidebar.title("🏨 Navegación")
pagina = st.sidebar.radio("Selecciona una sección:", [
    "🏠 Resumen del proyecto",
    "📊 Exploración de datos",
    "⚙️ Modelo y validación",
    "🔮 Predicción del mes siguiente",
    "📈 Análisis de resultados (TEST)",
])
st.sidebar.markdown("---")
st.sidebar.subheader("📁 Archivos")
# Detecta automáticamente ambos nombres usados en notebook/GitHub.
_ruta_default = os.environ.get("RUTA_SALIDAS", "")
if not _ruta_default:
    _candidatas = ["salidas-hito2", "salidas_hito2"]
    _ruta_default = next((r for r in _candidatas if os.path.isdir(r)), _candidatas[0])
RUTA_SALIDAS = st.sidebar.text_input("Carpeta de salidas del notebook", _ruta_default)
RUTA_DATOS = st.sidebar.text_input("Carpeta con los CSV de MINCETUR (solo para Exploración)",
                                   os.environ.get("RUTA_DATOS", "MINCETUR_OCUPABILIDAD"))

st.title("🏨 Predicción de ocupación hotelera del mes siguiente (t+1)")
st.markdown("##### Grupo 5 · SI709 Business Predictive Analytics · Datos MINCETUR por segmento hotelero")
st.markdown("---")

# Las páginas distintas a Exploración requieren los CSV exportados por el notebook.
# El modelo puede cargarse desde la carpeta del repositorio o subirse desde el PC.
if pagina != "📊 Exploración de datos":
    archivos_csv_requeridos = [a for a in ARCHIVOS if a != "modelo_tnoh.joblib"]
    falta = [a for a in archivos_csv_requeridos
             if not os.path.exists(os.path.join(RUTA_SALIDAS, a))]
    if falta:
        st.error(f"Faltan archivos CSV en `{RUTA_SALIDAS}`: " + ", ".join(f"`{a}`" for a in falta))
        st.info("Sube los CSV exportados por la sección 11 del notebook a la carpeta indicada.")
        st.stop()

    
 st.sidebar.markdown("---")
    st.sidebar.subheader("🧠 Modelo de predicción")
    modelo_subido = st.sidebar.file_uploader(
        "Sube modelo_tnoh.joblib desde tu computadora",
        type=["joblib"],
        help="Selecciona el archivo modelo_tnoh.joblib exportado desde la sección 11 de Google Colab."
    )

    try:
        if modelo_subido is not None:
            contenido_modelo = modelo_subido.getvalue()
            if len(contenido_modelo) < 1024:
                raise ValueError(
                    f"El archivo subido pesa solo {len(contenido_modelo)} bytes. "
                    "No parece ser el modelo entrenado completo."
                )
            if contenido_modelo.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError("Seleccionaste un puntero Git LFS, no el archivo binario del modelo.")
            paquete = joblib.load(io.BytesIO(contenido_modelo))
            st.sidebar.success("Modelo cargado desde tu computadora.")
        else:
            ruta_modelo = os.path.join(RUTA_SALIDAS, "modelo_tnoh.joblib")
            if not os.path.isfile(ruta_modelo):
                st.warning("Todavía no hay un modelo disponible. Sube `modelo_tnoh.joblib` en la barra lateral para habilitar la predicción.")
                st.stop()
            if os.path.getsize(ruta_modelo) < 1024:
                raise ValueError(
                    f"El archivo de la carpeta pesa solo {os.path.getsize(ruta_modelo)} bytes. "
                    "Sube el modelo completo usando el botón de la barra lateral."
                )
            with open(ruta_modelo, "rb") as f:
                cabecera = f.read(100)
            if cabecera.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError("El archivo local es un puntero Git LFS, no el modelo binario.")
            paquete = cargar_modelo(RUTA_SALIDAS)

        claves = {"modelo", "cat_cols", "num_cols"}
        if not isinstance(paquete, dict) or not claves.issubset(paquete):
            raise ValueError(
                "El archivo no contiene las claves esperadas: modelo, cat_cols y num_cols. "
                "Vuelve a exportarlo desde la sección 11 del notebook."
            )
    except Exception as e:
        st.error("No se pudo cargar el modelo de predicción.")
        st.code(f"{type(e).__name__}: {e}")
        st.info("Comprueba que el archivo .joblib se pueda abrir en Google Colab y que las versiones de Python y librerías sean compatibles.")
        st.stop()


    pronostico = cargar_csv(RUTA_SALIDAS, "pronostico_siguiente_mes.csv")
    pred_test = cargar_csv(RUTA_SALIDAS, "predicciones_test.csv")
    m_cv = cargar_csv(RUTA_SALIDAS, "metricas_cv.csv")
    m_base = cargar_csv(RUTA_SALIDAS, "metricas_baselines_cv.csv")
    m_mes = cargar_csv(RUTA_SALIDAS, "metricas_mes_cv.csv")
    m_test = cargar_csv(RUTA_SALIDAS, "metricas_test.csv")
    m_nivel = cargar_csv(RUTA_SALIDAS, "metricas_test_por_nivel.csv")
    MAE_TEST = float(m_test.iloc[-1]["MAE"])

# ============================================================================
# PÁGINA 0: RESUMEN
# ============================================================================
if pagina == "🏠 Resumen del proyecto":
    st.header("🏠 Resumen del proyecto")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("""
**Problema.** Con la información disponible al cierre del mes *t*, predecir el **% de ocupación de
habitaciones (TNOH)** del mes *t+1* para cada **segmento hotelero** (departamento × clase × categoría).

| Elemento | Definición |
|---|---|
| **Horizonte** | Un mes adelante (t+1) |
| **Target** | `TARGET` = TNOH (%) del mes t+1 |
| **Unidad de análisis** | Segmento agregado publicado por MINCETUR (no hoteles individuales) |
| **Predictores** | Solo información del mes t o anterior (t, t-1, t-2 y mismo mes del año anterior) → sin fuga |
| **Modelo final** | XGBoost con variables del mes t + rezagos |
| **Validación** | CV temporal expansiva (2019, 2022, 2023) y TEST único: ene-2024 → jun-2025 |

**Usuarios y decisión.** Gremios hoteleros, cadenas con presencia regional, DIRCETUR/MINCETUR y gerencias
comerciales que planifican personal, promociones y tarifas según la ocupación esperada de su segmento.
Un hotel individual la usa como **referencia de mercado**.
""")
    with c2:
        st.subheader("Desempeño en TEST")
        modelo_fila = m_test.iloc[-1]
        base_fila = m_test.iloc[0]
        st.metric("MAE del modelo", f"{modelo_fila['MAE']:.2f} pp",
                  f"{modelo_fila['MAE'] - base_fila['MAE']:+.2f} vs baseline último valor", delta_color="inverse")
        st.metric("RMSE", f"{modelo_fila['RMSE']:.2f} pp")
        st.metric("R²", f"{modelo_fila['R2']:.3f}")
        mejora = (1 - modelo_fila["MAE"] / base_fila["MAE"]) * 100
        st.success(f"El modelo reduce el error un **{mejora:.1f} %** frente a repetir el último valor observado.")
    st.dataframe(m_test.round(3), hide_index=True)
    st.caption("pp = puntos porcentuales. Cifras tomadas de `metricas_test.csv`.")

# ============================================================================
# PÁGINA 1: EXPLORACIÓN
# ============================================================================
elif pagina == "📊 Exploración de datos":
    st.header("📊 Exploración de datos")
    df = None
    if os.path.isdir(RUTA_DATOS) and glob.glob(os.path.join(RUTA_DATOS, "*.csv")):
        try:
            df = cargar_datos_carpeta(RUTA_DATOS)
        except Exception as e:
            st.error(f"No se pudieron leer los CSV de `{RUTA_DATOS}`: {e}")
    if df is None:
        subidos = st.file_uploader("O sube los CSV originales de MINCETUR (puedes seleccionar varios):",
                                   type=["csv"], accept_multiple_files=True)
        if subidos:
            try:
                df = preparar_datos(pd.concat([leer_csv_crudo(f) for f in subidos], ignore_index=True))
            except Exception as e:
                st.error(f"Error al leer los archivos: {e}")
    if df is None:
        st.info(f"Coloca los CSV en `{RUTA_DATOS}` o súbelos aquí para ver el análisis exploratorio.")
        st.stop()

    incluir_test = st.checkbox(f"Incluir el periodo de TEST (≥ {FECHA_CORTE_TEST.date()})", value=False,
                               help="El notebook hace el EDA solo con TRAIN para no filtrar información del TEST.")
    df_eda = df if incluir_test else df[df["PERIODO"] < FECHA_CORTE_TEST]
    st.success(f"✅ {len(df_eda):,} registros · {df_eda['PERIODO'].min():%Y-%m} → {df_eda['PERIODO'].max():%Y-%m}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📋 Vista general", "📉 Serie nacional", "🗓️ Estacionalidad",
                                            "🧹 Calidad", "🗺️ Por departamento"])
    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Registros", f"{len(df_eda):,}")
        c2.metric("Departamentos", df_eda["DEPARTAMENTO"].nunique())
        c3.metric("Segmentos", df_eda[SEG].drop_duplicates().shape[0])
        c4.metric("Nulos", int(df_eda.isna().sum().sum()))
        st.write("**Registros por nivel de agregación:**")
        st.dataframe(df_eda["NIVEL"].value_counts().rename("Registros"))
        st.dataframe(df_eda.head(10))

    with tab2:
        s = serie_nacional(df_eda)
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(s, color="teal", label="TNOH nacional mensual")
        ax.plot(s.rolling(12, min_periods=6).mean(), color="black", ls="--", label="Media móvil 12 meses")
        ax.axvspan(COVID_INI, COVID_FIN, color="orange", alpha=0.2, label="COVID")
        ax.set_ylabel("TNOH (%)"); ax.legend(); ax.set_title("Serie nacional de ocupación de habitaciones")
        fig_a_st(fig)
        etapas = pd.cut(s.index, [pd.Timestamp("2014-12-31"), pd.Timestamp("2020-02-29"),
                                  pd.Timestamp("2021-12-31"), pd.Timestamp("2100-01-01")],
                        labels=["Pre-COVID (hasta feb-2020)", "COVID (mar-2020 a 2021)", "Post-COVID (2022 en adelante)"])
        st.dataframe(s.groupby(etapas, observed=True).agg(["mean", "std", "min", "max"]).round(2))
        st.caption("La serie cae con el confinamiento y se recupera sin volver al nivel pre-pandemia "
                   "(cambio estructural): por eso el modelo usa rezagos y un indicador COVID.")

    with tab3:
        s = serie_nacional(df_eda)
        sin_covid = s[(s.index < COVID_INI) | (s.index > COVID_FIN)].dropna()
        est = pd.DataFrame({"TNOH": sin_covid.values, "MES": sin_covid.index.month})
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        sns.boxplot(data=est, x="MES", y="TNOH", ax=axes[0], color="skyblue")
        axes[0].set_title("TNOH nacional por mes (sin periodo COVID)")
        for anio in sorted(set(s.index.year) - {2020, 2021})[-5:]:
            sa = s[str(anio)]
            axes[1].plot(sa.index.month, sa.values, marker="o", label=anio)
        axes[1].set_xticks(range(1, 13)); axes[1].set_title("Perfil mensual por año"); axes[1].legend()
        plt.tight_layout(); fig_a_st(fig)

    with tab4:
        sin_act = (df_eda[["TNOH EN EL MES(%)", "TNOC EN EL MES(%)", "PROM PERMANENCIA(DÍAS)", "TOTAL DE ARRIBOS EN EL MES",
                           "TOTAL PERNOCT MES", "TOTAL EMPLEO EN EL MES"]] == 0).all(axis=1)
        c1, c2, c3 = st.columns(3)
        c1.metric("Registros sin actividad", f"{int(sin_act.sum()):,}", f"{sin_act.mean() * 100:.1f} %", delta_color="off")
        c2.metric("TNOH > 100 % (→ NaN)", int(df_eda["TNOH EN EL MES(%)"].isna().sum()))
        c3.metric("Claves duplicadas", int(df_eda.duplicated(["PERIODO"] + SEG).sum()))
        fig, ax = plt.subplots(figsize=(12, 3.5))
        sin_act.groupby(df_eda["PERIODO"]).mean().mul(100).plot(ax=ax, color="firebrick")
        ax.axvspan(COVID_INI, COVID_FIN, color="orange", alpha=0.2)
        ax.set_ylabel("%"); ax.set_title("% de segmentos sin actividad por mes")
        fig_a_st(fig)
        st.caption("Se conservan: son observaciones reales (TNOH = 0 %) y se concentran en la pandemia.")

    with tab5:
        depto = st.selectbox("Departamento", sorted(df_eda["DEPARTAMENTO"].unique()),
                             index=sorted(df_eda["DEPARTAMENTO"].unique()).index("CUSCO")
                             if "CUSCO" in set(df_eda["DEPARTAMENTO"]) else 0)
        d = df_eda[(df_eda["DEPARTAMENTO"] == depto) & (df_eda["NIVEL"] == "TOTAL DEPARTAMENTO")].sort_values("PERIODO")
        fig, ax = plt.subplots(figsize=(12, 3.8))
        ax.plot(d["PERIODO"], d["TNOH EN EL MES(%)"], color="teal")
        ax.axvspan(COVID_INI, COVID_FIN, color="orange", alpha=0.2)
        ax.set_ylabel("TNOH (%)"); ax.set_title(f"TNOH mensual - {depto} (total departamento)")
        fig_a_st(fig)

# ============================================================================
# PÁGINA 2: MODELO Y VALIDACIÓN
# ============================================================================
elif pagina == "⚙️ Modelo y validación":
    st.header("⚙️ Modelo y validación")
    st.markdown("""
La selección del modelo se hizo **solo con TRAIN** mediante **validación cruzada temporal expansiva**
(entrena con todo lo anterior y valida en el año siguiente):

| Fold | Entrena con objetivos | Valida en |
|---|---|---|
| 1 | 2015 – 2018 | 2019 |
| 2 | 2015 – 2021 | 2022 |
| 3 | 2015 – 2022 | 2023 |

No se valida en 2020–2021 por ser un régimen excepcional (COVID).
""")
    tab1, tab2, tab3, tab4 = st.tabs(["🏁 Comparación en CV", "🗓️ Representación del MES",
                                      "🧪 Resultado en TEST", "🏷️ Importancia de variables"])
    with tab1:
        t = m_cv.copy()
        etq = t["Modelo"] + np.where(t["Variables"] == "-", "", " (" + t["Variables"] + ")")
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.barh(etq, t["MAE_CV"], color=["firebrick" if "Baseline" in e else "teal" for e in etq])
        ax.invert_yaxis(); ax.set_xlabel("MAE promedio CV (puntos porcentuales)")
        ax.set_title("Modelos vs baselines - CV temporal (TRAIN)")
        plt.tight_layout(); fig_a_st(fig)
        st.dataframe(t.round(3), hide_index=True)
        mejor = t[~t["Modelo"].str.startswith("Baseline")].iloc[0]
        naive = m_base.loc[m_base["Baseline"].str.contains("último"), "MAE"].iloc[0]
        st.success(f"Mejor en CV: **{mejor['Modelo']}** con \"{mejor['Variables']}\" · MAE {mejor['MAE_CV']:.3f} "
                   f"vs baseline último valor {naive:.3f} ({(1 - mejor['MAE_CV'] / naive) * 100:.1f} % menos error).")
    with tab2:
        st.write("Se compararon tres formas de representar el mes (decisión con CV):")
        st.dataframe(m_mes.round(3), hide_index=True)
        st.caption("El número 1-12 trata diciembre y enero como extremos; seno/coseno corrige la discontinuidad pero "
                   "una sola onda no captura dos picos al año; one-hot da un efecto libre por mes.")
    with tab3:
        st.dataframe(m_test.round(3), hide_index=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        axes[0].barh(m_test["Modelo"], m_test["MAE"], color=["firebrick", "firebrick", "teal"])
        axes[0].invert_yaxis(); axes[0].set_xlabel("MAE (pp)"); axes[0].set_title("MAE en TEST")
        axes[1].barh(m_test["Modelo"], m_test["R2"], color=["firebrick", "firebrick", "teal"])
        axes[1].invert_yaxis(); axes[1].set_xlabel("R²"); axes[1].set_title("R² en TEST")
        plt.tight_layout(); fig_a_st(fig)
        st.write("**Error por nivel de agregación:**")
        st.dataframe(m_nivel.round(3), hide_index=True)
        st.caption("El error es menor en los totales por departamento que en los segmentos de detalle "
                   "(series pequeñas y volátiles).")
    with tab4:
        imp = importancia_variables(paquete)
        fig, ax = plt.subplots(figsize=(9, 6))
        imp.head(15)[::-1].plot(kind="barh", color="teal", ax=ax)
        ax.set_title("Importancia de variables - XGBoost final"); plt.tight_layout(); fig_a_st(fig)
        st.caption("El TNOH del mes t domina, coherente con la autocorrelación observada en el EDA.")

# ============================================================================
# PÁGINA 3: PREDICCIÓN
# ============================================================================
elif pagina == "🔮 Predicción del mes siguiente":
    mes_obj = pronostico["PERIODO_OBJ"].iloc[0]
    st.header(f"🔮 Predicción de ocupación para {mes_obj:%Y-%m}")
    tab1, tab2 = st.tabs(["🎯 Por segmento (con escenarios)", "🗺️ Panorama por departamento"])

    with tab1:
        st.markdown("Elige un segmento y, si quieres, **ajusta el TNOH del último mes** para simular un escenario.")
        c1, c2, c3 = st.columns(3)
        deptos = sorted(pronostico["DEPARTAMENTO"].unique())
        depto = c1.selectbox("Departamento", deptos, index=deptos.index("CUSCO") if "CUSCO" in deptos else 0)
        clases = sorted(pronostico.loc[pronostico["DEPARTAMENTO"] == depto, "DESCRIPCIÓN CLASE"].unique())
        clase = c2.selectbox("Clase", clases, index=clases.index("TODAS CONSOLIDADAS") if "TODAS CONSOLIDADAS" in clases else 0)
        m = (pronostico["DEPARTAMENTO"] == depto) & (pronostico["DESCRIPCIÓN CLASE"] == clase)
        cats = sorted(pronostico.loc[m, "DESCRIPCIÓN CATEGORÍA"].unique())
        cat = c3.selectbox("Categoría", cats, index=cats.index("TODAS CONSOLIDADAS") if "TODAS CONSOLIDADAS" in cats else 0)

        fila = pronostico[m & (pronostico["DESCRIPCIÓN CATEGORÍA"] == cat)].head(1)
        if fila.empty:
            st.warning("No hay datos del último mes para ese segmento.")
        else:
            tnoh_obs = float(fila["TNOH_T"].iloc[0])
            ajuste = st.slider("TNOH del último mes (%) - ajústalo para simular un escenario",
                               0.0, 100.0, float(round(min(max(tnoh_obs, 0), 100), 1)), 0.5)
            p_base = predecir_segmento(paquete, fila, tnoh_obs)
            p_esc = predecir_segmento(paquete, fila, ajuste)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(f"Ocupación esperada {mes_obj:%Y-%m}", f"{p_esc:.1f} %",
                      f"{p_esc - p_base:+.1f} pp vs escenario observado" if abs(ajuste - tnoh_obs) > 1e-9 else None)
            k2.metric("Nivel de demanda", nivel_demanda(p_esc))
            k3.metric("Último valor observado", f"{tnoh_obs:.1f} %")
            k4.metric("Margen de error (MAE en TEST)", f"± {MAE_TEST:.1f} pp")
            st.progress(min(max(p_esc / 100, 0.0), 1.0))
            st.caption(f"Rango orientativo: {max(p_esc - MAE_TEST, 0):.1f} % – {min(p_esc + MAE_TEST, 100):.1f} %. "
                       "El error es mayor en segmentos de detalle pequeños que en totales por departamento.")

            hist = [("t-2", fila["TNOH_T2"].iloc[0]), ("t-1", fila["TNOH_T1"].iloc[0]), ("t", ajuste)]
            fig, ax = plt.subplots(figsize=(8, 3.8))
            xs = [h[0] for h in hist] + ["t+1 (predicción)"]
            ys = [h[1] for h in hist] + [p_esc]
            ax.plot(xs[:3], ys[:3], marker="o", color="teal", label="Observado / escenario")
            ax.plot(xs[2:], ys[2:], marker="o", ls="--", color="firebrick", label="Predicción")
            ax.fill_between(xs[2:], [ys[2], max(p_esc - MAE_TEST, 0)], [ys[2], min(p_esc + MAE_TEST, 100)],
                            color="firebrick", alpha=0.12)
            ax.set_ylabel("TNOH (%)"); ax.set_title(f"{depto} · {clase} · {cat}"); ax.legend()
            fig_a_st(fig)

    with tab2:
        tot = pronostico[pronostico["NIVEL"] == "TOTAL DEPARTAMENTO"].copy()
        tot["CAMBIO_PP"] = tot["TNOH_PREDICHO"] - tot["TNOH_T"]
        tot = tot.sort_values("TNOH_PREDICHO", ascending=False)
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(tot["DEPARTAMENTO"], tot["TNOH_PREDICHO"], color="teal", label="Predicción t+1")
        ax.scatter(tot["TNOH_T"], tot["DEPARTAMENTO"], color="black", zorder=3, s=18, label="Último observado (t)")
        ax.invert_yaxis(); ax.set_xlabel("TNOH (%)"); ax.legend()
        ax.set_title(f"Ocupación esperada por departamento - {mes_obj:%Y-%m}")
        plt.tight_layout(); fig_a_st(fig)
        st.dataframe(tot[["DEPARTAMENTO", "TNOH_T2", "TNOH_T1", "TNOH_T", "TNOH_PREDICHO", "CAMBIO_PP"]].round(2),
                     hide_index=True)
        st.download_button("📥 Descargar pronóstico de todos los segmentos (CSV)",
                           pronostico.to_csv(index=False).encode("utf-8-sig"),
                           file_name="pronostico_siguiente_mes.csv", mime="text/csv")

# ============================================================================
# PÁGINA 4: ANÁLISIS DE RESULTADOS
# ============================================================================
elif pagina == "📈 Análisis de resultados (TEST)":
    st.header("📈 Análisis de resultados en TEST (ene-2024 → jun-2025)")
    c1, c2 = st.columns(2)
    niveles = c1.multiselect("Nivel de agregación", sorted(pred_test["NIVEL"].unique()),
                             default=sorted(pred_test["NIVEL"].unique()))
    deptos_t = ["(todos)"] + sorted(pred_test["DEPARTAMENTO"].unique())
    depto_f = c2.selectbox("Departamento", deptos_t)
    d = pred_test[pred_test["NIVEL"].isin(niveles)]
    if depto_f != "(todos)":
        d = d[d["DEPARTAMENTO"] == depto_f]
    if d.empty:
        st.warning("No hay datos con esos filtros.")
        st.stop()

    mae_m = d["ERROR_ABS"].mean()
    mae_b = (d["TNOH_REAL"] - d["TNOH_MES_ANTERIOR"]).abs().mean()
    k1, k2, k3 = st.columns(3)
    k1.metric("MAE del modelo", f"{mae_m:.2f} pp")
    k2.metric("MAE baseline (último valor)", f"{mae_b:.2f} pp")
    k3.metric("Mejora", f"{(1 - mae_m / mae_b) * 100:.1f} %")

    tab1, tab2, tab3 = st.tabs(["🎯 Real vs predicho", "📅 Error en el tiempo y por departamento", "📈 Serie de un segmento"])
    with tab1:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        axes[0].scatter(d["TNOH_REAL"], d["TNOH_PREDICHO"], s=4, alpha=0.3)
        axes[0].plot([0, 100], [0, 100], "r--"); axes[0].set_xlabel("TNOH real"); axes[0].set_ylabel("TNOH predicho")
        axes[0].set_title("Real vs predicho")
        axes[1].hist(d["TNOH_REAL"] - d["TNOH_PREDICHO"], bins=60, color="teal")
        axes[1].set_xlabel("Real − Predicho"); axes[1].set_title("Residuos")
        plt.tight_layout(); fig_a_st(fig)
    with tab2:
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
        d.groupby("PERIODO_OBJ")["ERROR_ABS"].mean().plot(ax=axes[0], marker="o", color="firebrick")
        axes[0].set_ylabel("MAE (pp)"); axes[0].set_title("MAE por mes objetivo")
        d.groupby("DEPARTAMENTO")["ERROR_ABS"].mean().sort_values().tail(12).plot(kind="barh", ax=axes[1], color="teal")
        axes[1].set_xlabel("MAE (pp)"); axes[1].set_title("12 departamentos con mayor error")
        plt.tight_layout(); fig_a_st(fig)
    with tab3:
        a, b, c = st.columns(3)
        dep = a.selectbox("Departamento ", sorted(pred_test["DEPARTAMENTO"].unique()),
                          index=sorted(pred_test["DEPARTAMENTO"].unique()).index("LIMA")
                          if "LIMA" in set(pred_test["DEPARTAMENTO"]) else 0, key="seg_dep")
        cl = sorted(pred_test.loc[pred_test["DEPARTAMENTO"] == dep, "DESCRIPCIÓN CLASE"].unique())
        clase = b.selectbox("Clase ", cl, index=cl.index("TODAS CONSOLIDADAS") if "TODAS CONSOLIDADAS" in cl else 0, key="seg_cl")
        ca = sorted(pred_test.loc[(pred_test["DEPARTAMENTO"] == dep) & (pred_test["DESCRIPCIÓN CLASE"] == clase),
                                  "DESCRIPCIÓN CATEGORÍA"].unique())
        cat = c.selectbox("Categoría ", ca, index=ca.index("TODAS CONSOLIDADAS") if "TODAS CONSOLIDADAS" in ca else 0, key="seg_ca")
        s = pred_test[(pred_test["DEPARTAMENTO"] == dep) & (pred_test["DESCRIPCIÓN CLASE"] == clase) &
                      (pred_test["DESCRIPCIÓN CATEGORÍA"] == cat)].sort_values("PERIODO_OBJ")
        if s.empty:
            st.warning("Ese segmento no tiene datos en TEST.")
        else:
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(s["PERIODO_OBJ"], s["TNOH_REAL"], marker="o", label="Real")
            ax.plot(s["PERIODO_OBJ"], s["TNOH_PREDICHO"], marker="x", label="Predicho")
            ax.plot(s["PERIODO_OBJ"], s["TNOH_MES_ANTERIOR"], ls=":", color="gray", label="Último valor (baseline)")
            ax.set_ylabel("TNOH (%)"); ax.set_title(f"{dep} · {clase} · {cat}"); ax.legend()
            fig_a_st(fig)
            st.caption(f"MAE del segmento: {s['ERROR_ABS'].mean():.2f} pp")
    st.markdown("---")
    st.subheader("⚠️ Limitaciones")
    st.markdown("""
- Sin variables externas (feriados, eventos, clima, reservas, conectividad aérea).
- Reacciona con retraso a caídas bruscas (p. ej. Piura 2025).
- Supone que los datos del mes *t* están disponibles antes de que empiece *t+1*.
- Es una referencia por **segmento/región**, no la ocupación de un hotel individual.
""")
