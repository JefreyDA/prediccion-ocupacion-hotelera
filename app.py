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

st.markdown("---")
st.markdown("<div style='text-align:center;color:#666'>Grupo 5 · SI709 Business Predictive Analytics</div>",
            unsafe_allow_html=True)
