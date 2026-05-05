from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.app_services import (
    ReporteLimpiezaDatos,
    cargar_dataset_ejemplo as _cargar_dataset_ejemplo,
    comparar_metodos as _comparar_metodos,
    datos_por_defecto as _datos_por_defecto,
    df_a_csv as _df_a_csv,
    figura_ajuste as _figura_ajuste,
    figura_diagnostico_residuos as _figura_diagnostico_residuos,
    figura_residuos as _figura_residuos,
    fmt as _fmt,
    mostrar_reporte_limpieza as _mostrar_reporte_limpieza,
    normalizar_dataframe as _normalizar_dataframe,
    parsear_pares_texto as _parsear_pares_texto,
    parsear_pesos_texto as _parsear_pesos_texto,
    reporte_markdown as _reporte_markdown,
    resumen_exportable as _resumen_exportable,
    resumen_residuos as _resumen_residuos,
    tabla_detallada as _tabla_detallada,
)
from src.minimos_cuadrados import (
    calcular_recta_minimos_cuadrados,
    calcular_residuos,
    predecir,
)


def _aplicar_estilos() -> None:
    """Inyecta todos los estilos CSS de la interfaz Streamlit."""

    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Fraunces:opsz,wght@9..144,500;9..144,700&display=swap');

            :root {
                --forest-950: #08140d;
                --forest-900: #0f281a;
                --forest-850: #154128;
                --forest-800: #1b5e20;
                --forest-700: #2e7d32;
                --forest-600: #3f9651;
                --forest-500: #58b36a;
                --forest-200: #cfe8d4;
                --forest-100: #e9f4ec;
                --forest-50: #f5faf6;
                --surface: #ffffff;
                --surface-soft: #f9fdf9;
                --text-950: #0b1a10;
                --text-900: #15261a;
                --text-700: #36523c;
                --text-600: #4a6a53;
                --border: #bfd8c5;
                --border-strong: #94bc9b;
                --shadow-soft: 0 14px 30px rgba(15, 40, 26, 0.08);
                --shadow-mid: 0 22px 50px rgba(15, 40, 26, 0.13);
                --sidebar-text: #0a2013;
                --sidebar-muted: #244e32;
                --accent: #1f8a5b;
                --accent-strong: #155f3f;
                --accent-soft: #e7f5ee;
            }

            @keyframes fadeUp {
                from { opacity: 0; transform: translateY(12px); }
                to { opacity: 1; transform: translateY(0); }
            }

            @keyframes shimmerSweep {
                0% { transform: translateX(-120%); opacity: 0; }
                15% { opacity: 0.16; }
                100% { transform: translateX(220%); opacity: 0; }
            }

            @keyframes gradientShift {
                0% { background-position: 0% 50%; }
                50% { background-position: 100% 50%; }
                100% { background-position: 0% 50%; }
            }

            @keyframes softPop {
                from { opacity: 0; transform: translateY(10px) scale(0.985); }
                to { opacity: 1; transform: translateY(0) scale(1); }
            }

            @keyframes pulseGlow {
                0% { box-shadow: 0 0 0 rgba(31, 138, 91, 0.0); }
                50% { box-shadow: 0 0 26px rgba(31, 138, 91, 0.24); }
                100% { box-shadow: 0 0 0 rgba(31, 138, 91, 0.0); }
            }

            .stApp {
                background:
                    radial-gradient(1300px 680px at -8% -12%, rgba(88, 179, 106, 0.19), transparent 72%),
                    radial-gradient(920px 520px at 102% -10%, rgba(21, 65, 40, 0.18), transparent 72%),
                    linear-gradient(180deg, rgba(229, 244, 232, 0.26), rgba(240, 250, 242, 0.18)),
                    var(--forest-50);
                color: var(--text-950);
                font-family: 'Manrope', sans-serif;
                font-size: 16px;
            }

            .block-container {
                max-width: 1220px;
                padding-top: 1.2rem;
                padding-bottom: 1.8rem;
                animation: fadeUp 0.42s ease-out;
            }

            .stApp p,
            .stApp li,
            .stApp label,
            .stApp span,
            .stApp div,
            .stApp small {
                color: var(--text-900);
                line-height: 1.42;
            }

            .stApp h1,
            .stApp h2,
            .stApp h3 {
                color: var(--forest-900);
                letter-spacing: 0.01em;
            }

            .stApp h2 {
                font-size: clamp(1.42rem, 1.2vw + 1rem, 1.9rem);
                font-weight: 800;
            }

            .stApp h3 {
                font-size: clamp(1.04rem, 0.8vw + 0.8rem, 1.3rem);
                font-weight: 750;
            }

            [data-testid="stSidebar"] {
                background:
                    radial-gradient(460px 220px at 8% -8%, rgba(31,138,91,0.22), transparent 72%),
                    linear-gradient(180deg, #f5fcf8, #e9f6ef);
                border-right: 1px solid #b8dac8;
                box-shadow: 4px 0 20px rgba(15, 40, 26, 0.06);
                animation: softPop 0.45s ease-out;
            }

            [data-testid="stSidebar"] * {
                color: var(--sidebar-text) !important;
                font-weight: 670;
            }

            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3,
            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
                color: var(--sidebar-text) !important;
            }

            [data-testid="stSidebar"] .stCaption,
            [data-testid="stSidebar"] small {
                color: var(--sidebar-muted) !important;
                font-weight: 720;
                opacity: 0.95;
            }

            [data-testid="stTabs"] [role="tablist"] {
                gap: 0.42rem;
                background: #f5fbf6;
                border: 1px solid var(--border);
                border-radius: 14px;
                padding: 0.42rem;
                box-shadow: 0 8px 18px rgba(15, 40, 26, 0.06);
            }

            [data-testid="stTabs"] [role="tab"] {
                background: #ebf6ed;
                color: var(--forest-850);
                border-radius: 11px;
                border: 1px solid #c2dcc8;
                padding: 0.48rem 1rem;
                font-weight: 700;
                font-size: 0.94rem;
                transition: all 0.2s ease;
            }

            [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
                background: var(--forest-800);
                color: #ffffff;
                border-color: var(--forest-800);
                box-shadow: 0 7px 15px rgba(21, 65, 40, 0.25);
            }

            [data-testid="stTabs"] [role="tab"]:hover {
                transform: translateY(-1px);
                border-color: var(--forest-600);
            }

            .hero {
                position: relative;
                overflow: hidden;
                background: linear-gradient(132deg, rgba(10,30,18,0.98), rgba(21,95,63,0.95), rgba(31,138,91,0.9));
                background-size: 170% 170%;
                animation: gradientShift 12s ease infinite;
                border-radius: 22px;
                padding: 1.58rem 1.8rem;
                color: white;
                box-shadow: var(--shadow-mid);
                margin-bottom: 1.2rem;
                border: 1px solid rgba(198, 231, 204, 0.34);
            }

            .hero::before {
                content: "";
                position: absolute;
                inset: 0;
                background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.18), transparent);
                transform: translateX(-120%);
                animation: shimmerSweep 5.2s ease-in-out infinite;
                pointer-events: none;
            }

            .hero::after {
                content: "";
                position: absolute;
                width: 170px;
                height: 170px;
                border-radius: 999px;
                right: -38px;
                top: -40px;
                background: radial-gradient(circle, rgba(231,245,238,0.28), rgba(231,245,238,0));
                animation: pulseGlow 3.8s ease-in-out infinite;
                pointer-events: none;
            }

            .hero h1 {
                font-family: 'Fraunces', serif;
                margin-bottom: 0.28rem;
                font-size: clamp(1.78rem, 1.9vw + 1rem, 2.4rem);
                line-height: 1.1;
                letter-spacing: 0.02em;
                color: #f5fff7;
            }

            .hero p {
                margin: 0;
                opacity: 0.96;
                font-size: 1.03rem;
                color: #f4fff6;
                max-width: 74ch;
            }

            .hero-badge {
                display: inline-block;
                background: rgba(231, 245, 238, 0.2);
                color: #f1fff3;
                border: 1px solid rgba(231, 245, 238, 0.52);
                border-radius: 999px;
                padding: 0.24rem 0.74rem;
                font-size: 0.79rem;
                font-weight: 800;
                margin-bottom: 0.5rem;
                letter-spacing: 0.05em;
            }

            .hero-chip-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.44rem;
                margin-top: 0.78rem;
            }

            .hero-chip {
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                border-radius: 999px;
                padding: 0.24rem 0.62rem;
                background: rgba(231, 245, 238, 0.17);
                border: 1px solid rgba(231, 245, 238, 0.44);
                color: #f7fff9;
                font-size: 0.78rem;
                font-weight: 760;
                letter-spacing: 0.02em;
                animation: softPop 0.52s ease-out;
            }

            .hero-chip:nth-child(2) { animation-delay: 0.08s; }
            .hero-chip:nth-child(3) { animation-delay: 0.14s; }

            .bloque {
                position: relative;
                background: linear-gradient(180deg, #ffffff, #fbfefb);
                border-radius: 18px;
                padding: 1.16rem 1.24rem;
                box-shadow: var(--shadow-soft);
                border-left: 5px solid var(--forest-700);
                border: 1px solid #d3e5d7;
                margin-bottom: 1.08rem;
                transition: transform 0.22s ease, box-shadow 0.22s ease;
            }

            .bloque:hover {
                transform: translateY(-2px);
                box-shadow: 0 18px 36px rgba(15, 40, 26, 0.13);
            }

            .manual-card {
                background: linear-gradient(180deg, #fbfefb, #f3faf4);
                border: 1px solid #d0e3d4;
                border-radius: 14px;
                padding: 0.86rem 0.94rem;
                min-height: 110px;
                box-shadow: 0 10px 18px rgba(15, 40, 26, 0.06);
            }

            .manual-card h4 {
                margin: 0 0 0.35rem 0;
                color: var(--forest-900);
                font-size: 1rem;
                font-weight: 800;
            }

            .manual-card p {
                margin: 0;
                color: var(--text-900);
                font-size: 0.93rem;
                line-height: 1.4;
            }

            .formula-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
                gap: 0.7rem;
                margin: 0.5rem 0 0.9rem;
            }

            .formula-card {
                background: linear-gradient(180deg, #ffffff, #f8fcfa);
                border: 1px solid #c8e0d2;
                border-left: 4px solid var(--accent);
                border-radius: 12px;
                padding: 0.7rem 0.8rem;
                box-shadow: 0 8px 16px rgba(21, 95, 63, 0.08);
                margin-bottom: 0.7rem;
                animation: softPop 0.42s ease-out;
            }

            .formula-title {
                color: var(--accent-strong);
                font-weight: 800;
                font-size: 0.92rem;
                letter-spacing: 0.01em;
                margin-bottom: 0.2rem;
            }

            .formula-help {
                color: #36523c;
                font-size: 0.86rem;
                margin-bottom: 0.2rem;
            }

            .operacion-card {
                background: linear-gradient(180deg, #ffffff, #f6fbf8);
                border: 1px solid #bddccb;
                border-top: 3px solid var(--accent);
                border-radius: 12px;
                padding: 0.7rem 0.8rem;
                box-shadow: 0 8px 16px rgba(21, 95, 63, 0.08);
                margin: 0.35rem 0 0.75rem;
                animation: softPop 0.46s ease-out;
            }

            .step-badge {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                min-width: 62px;
                padding: 0.14rem 0.44rem;
                border-radius: 999px;
                font-size: 0.72rem;
                font-weight: 800;
                letter-spacing: 0.02em;
                color: #ffffff;
                background: linear-gradient(180deg, var(--accent), var(--accent-strong));
                margin-right: 0.42rem;
            }

            .stunning-note {
                border: 1px dashed #b8dcca;
                border-radius: 12px;
                padding: 0.56rem 0.7rem;
                background: #f4fbf7;
                color: #1b4d34;
                font-size: 0.88rem;
                margin: 0.32rem 0 0.8rem;
            }

            .kpi {
                background: #ffffff;
                border: 1px solid #c5e3d4;
                border-radius: 15px;
                padding: 0.9rem 1rem;
                box-shadow: 0 10px 22px rgba(18,53,36,0.1);
                text-align: center;
                min-height: 102px;
                transition: transform 0.2s ease, box-shadow 0.2s ease;
                border-top: 4px solid var(--accent);
            }

            .kpi:hover {
                transform: translateY(-2px);
                box-shadow: 0 16px 26px rgba(18,53,36,0.14);
            }

            .kpi h3 {
                margin: 0;
                font-size: 0.92rem;
                color: var(--text-700);
                font-weight: 700;
            }

            .kpi p {
                margin: 0.24rem 0 0;
                font-size: 1.32rem;
                color: var(--forest-900);
                font-weight: 800;
            }

            [data-testid="stMetric"] {
                background: #fcfffd;
                border: 1px solid #cfe2d4;
                border-radius: 13px;
                padding: 0.62rem 0.84rem;
                min-height: 92px;
                box-shadow: 0 8px 18px rgba(15, 40, 26, 0.07);
            }

            [data-testid="stMetricLabel"],
            [data-testid="stMetricValue"],
            [data-testid="stMetricDelta"] {
                color: var(--forest-900) !important;
            }

            [data-testid="stAlertContainer"] {
                border-radius: 13px;
                border: 1px solid var(--border);
                background: #f4faf5;
                padding: 0.24rem;
                box-shadow: 0 7px 14px rgba(15, 40, 26, 0.07);
            }

            [data-testid="stInfo"] {
                background: #eef6ff;
                border-left: 4px solid #355f8a;
            }

            [data-testid="stSuccess"] {
                background: #eef7ef;
                border-left: 4px solid var(--forest-700);
            }

            [data-testid="stError"] {
                background: #fff2f2;
                border-left: 4px solid #b63f3f;
            }

            [data-testid="stAlertContainer"] * {
                color: var(--text-900) !important;
                font-weight: 600;
            }

            [data-testid="stBaseButton-secondary"] {
                border: 1px solid #7bad84;
                color: var(--forest-900);
                background: linear-gradient(180deg, #eef8ef, #e4f1e6);
                border-radius: 11px;
                font-weight: 800;
                transition: all 0.2s ease;
            }

            [data-testid="stBaseButton-secondary"]:hover {
                border: 1px solid var(--forest-700);
                color: #ffffff;
                background: linear-gradient(180deg, #2f7f3d, #246c30);
                transform: translateY(-1px);
            }

            .manual-help {
                background: #edf8ef;
                border: 1px solid #b8d6bf;
                border-radius: 10px;
                padding: 0.56rem 0.72rem;
                margin-top: 0.5rem;
                color: #204426 !important;
                font-size: 0.87rem;
                font-weight: 700;
            }

            [data-testid="stDataFrame"] {
                border: 1px solid #c1decf;
                border-radius: 12px;
                overflow: hidden;
                box-shadow: 0 9px 18px rgba(15, 40, 26, 0.08);
            }

            [data-testid="stDataFrame"] table,
            [data-testid="stDataFrame"] th,
            [data-testid="stDataFrame"] td {
                color: var(--text-900) !important;
            }

            [data-testid="stDataFrame"] th {
                background: var(--accent-soft) !important;
                color: var(--accent-strong) !important;
                font-weight: 800;
                border-bottom: 2px solid #b7dcc9 !important;
            }

            [data-baseweb="select"] > div,
            [data-baseweb="input"] > div {
                border-radius: 11px;
                border: 1px solid var(--border);
            }

            [data-baseweb="textarea"] textarea,
            [data-baseweb="input"] input,
            [data-baseweb="select"] > div {
                font-size: 0.95rem !important;
            }

            [data-baseweb="input"] input:focus,
            [data-baseweb="textarea"] textarea:focus,
            [data-baseweb="select"] > div:focus-within {
                outline: none !important;
                border-color: var(--accent) !important;
                box-shadow: 0 0 0 2px rgba(31, 138, 91, 0.18) !important;
            }

            [data-testid="stSidebar"] [data-baseweb="select"] > div,
            [data-testid="stSidebar"] [data-baseweb="input"] > div,
            [data-testid="stSidebar"] textarea,
            [data-testid="stSidebar"] input {
                background: #ffffff !important;
                border: 1px solid #bddcca !important;
                color: #113322 !important;
                box-shadow: inset 0 0 0 1px rgba(31, 138, 91, 0.06);
            }

            [data-testid="stSidebar"] [data-baseweb="select"] * {
                color: #113322 !important;
            }

            [data-testid="stSidebar"] textarea::placeholder,
            [data-testid="stSidebar"] input::placeholder {
                color: #5a7b69 !important;
            }

            [data-testid="stSidebar"] .stNumberInput button,
            [data-testid="stSidebar"] button[aria-label="Increment value"],
            [data-testid="stSidebar"] button[aria-label="Decrement value"] {
                background: #edf8f2 !important;
                border: 1px solid #b8dcca !important;
                color: #16573a !important;
            }

            [data-testid="stSidebar"] .stNumberInput button:hover,
            [data-testid="stSidebar"] button[aria-label="Increment value"]:hover,
            [data-testid="stSidebar"] button[aria-label="Decrement value"]:hover {
                background: #dff2e8 !important;
                border-color: #9cd0b7 !important;
                color: #0f3f2a !important;
            }

            [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
                background: linear-gradient(180deg, #eef9f3, #e3f3ea);
                border: 1px solid #9dcfb5;
                color: #0f3f2a;
                font-weight: 800;
            }

            [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
                background: linear-gradient(180deg, var(--accent), var(--accent-strong));
                border-color: var(--accent-strong);
                color: #ffffff;
            }

            [data-testid="stSidebar"] [role="radiogroup"] label,
            [data-testid="stSidebar"] .stSelectbox label,
            [data-testid="stSidebar"] .stNumberInput label,
            [data-testid="stSidebar"] .stTextArea label,
            [data-testid="stSidebar"] .stFileUploader label {
                color: var(--sidebar-text) !important;
                font-weight: 800 !important;
            }

            [data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] .stButton,
            [data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] .stNumberInput {
                margin-top: 0 !important;
            }

            .stNumberInput label,
            .stTextArea label,
            .stRadio label,
            .stFileUploader label {
                color: var(--forest-900) !important;
                font-weight: 760;
            }

            @media (prefers-reduced-motion: reduce) {
                .block-container,
                .bloque,
                .kpi,
                [data-testid="stTabs"] [role="tab"],
                [data-testid="stBaseButton-secondary"] {
                    animation: none !important;
                    transition: none !important;
                }

                .hero::before {
                    animation: none !important;
                }
            }

            @media (max-width: 860px) {
                .block-container {
                    padding-top: 1rem;
                }

                .hero {
                    padding: 1.12rem 1.02rem;
                }

                .hero h1 {
                    font-size: 1.56rem;
                }

                .kpi {
                    min-height: 92px;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _mostrar_hero() -> None:
    """Renderiza el encabezado principal de la aplicacion."""

    st.markdown(
        """
        <section class="hero">
            <span class="hero-badge">ANALISIS ESTADISTICO APLICADO</span>
            <h1>Recta de Minimos Cuadrados</h1>
            <p>
                Plataforma didactica para aprender, calcular y visualizar regresion lineal simple
                con metodologia profesional para analisis de datos en entornos reales.
            </p>
            <div class="hero-chip-row">
                <span class="hero-chip">Ajuste clasico, ponderado y robusto</span>
                <span class="hero-chip">Reporte descargable en CSV/Markdown</span>
                <span class="hero-chip">Diagnostico visual de residuos</span>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _mostrar_kpi(resultado) -> None:
    """Muestra tarjetas KPI con metricas de ajuste principales."""

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(
            f"""
            <div class="kpi">
                <h3>Pendiente (m)</h3>
                <p>{resultado.pendiente:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi2:
        st.markdown(
            f"""
            <div class="kpi">
                <h3>Intercepto (b)</h3>
                <p>{resultado.intercepto:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi3:
        st.markdown(
            f"""
            <div class="kpi">
                <h3>Bondad de ajuste R²</h3>
                <p>{resultado.r2:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi4:
        st.markdown(
            f"""
            <div class="kpi">
                <h3>RMSE</h3>
                <p>{resultado.rmse:.4f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    """Orquesta flujo completo de la app: entrada, calculo, visualizacion y analisis."""

    # Configuracion global de pagina y componentes visuales.
    st.set_page_config(
        page_title="Recta de Minimos Cuadrados - Analitica Lineal",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _aplicar_estilos()
    _mostrar_hero()

    # Panel lateral: seleccion de modo de ajuste.
    st.sidebar.header("Configuracion")
    modo_ui = st.sidebar.radio(
        "Modo de ajuste",
        [
            "Auto",
            "Clasico",
            "Forzar al origen (b=0)",
            "Ponderado",
            "Robusto (Theil-Sen)",
        ],
        index=0,
        help="Selecciona el algoritmo segun la presencia de outliers, el origen teorico y el peso de ciertas observaciones.",
    )

    mapa_modo = {
        "Auto": "auto",
        "Clasico": "clasico",
        "Forzar al origen (b=0)": "forzar_origen",
        "Ponderado": "ponderado",
        "Robusto (Theil-Sen)": "robusto_theil_sen",
    }
    modo = mapa_modo[modo_ui]

    # Ayuda contextual para que el usuario elija el algoritmo correcto.
    with st.sidebar.expander("Guia rapida: modos de ajuste", expanded=False):
        st.markdown(
            """
**Auto**: recomendado para uso general. El sistema elige el modo segun el comportamiento de los datos.

**Clasico**: util cuando la relacion entre $x$ e $y$ es lineal y no hay muchos valores atipicos.

**Forzar al origen ($b=0$)**: usar solo si teoricamente tiene sentido que al tener $x=0$ tambien se espere $y=0$.

**Ponderado**: ideal cuando algunas observaciones deben influir mas (por ejemplo, datos recientes o mediciones mas confiables).

**Robusto (Theil-Sen)**: recomendado cuando existen outliers o ruido fuerte; reduce la sensibilidad a valores extremos.
            """
        )

    estrategia_pesos = "Uniformes"
    pesos_custom: list[float] | None = None

    # Configuracion adicional exclusiva del modo ponderado.
    if modo == "ponderado":
        estrategia_pesos = st.sidebar.selectbox(
            "Estrategia de pesos",
            ["Uniformes", "Mayor peso a datos recientes", "Manual"],
            index=0,
        )
        if estrategia_pesos == "Manual":
            texto_pesos = st.sidebar.text_area(
                "Pesos (un valor por linea)",
                value="",
                height=110,
                placeholder="1\n1\n2\n3",
            )
            if texto_pesos.strip():
                try:
                    pesos_custom = _parsear_pesos_texto(texto_pesos)
                except Exception as exc:
                    st.sidebar.error(f"Pesos invalidos: {exc}")

    fuente = st.sidebar.radio("Fuente de datos", ["Manual", "CSV"], index=0)

    # Inicializacion de estado para persistir datos entre interacciones.
    if "df" not in st.session_state:
        st.session_state.df = _datos_por_defecto()

    # Flujo de captura manual.
    if fuente == "Manual":
        st.sidebar.caption("Ingresa datos en tabla o pegando pares x,y.")
        st.sidebar.caption("Controles rapidos")

        dataset_ejemplo = st.sidebar.selectbox(
            "Dataset de ejemplo",
            ["Base (interno)", "Limpio", "Con outliers", "Con incompletos"],
            index=0,
            help="Carga ejemplos distintos para demostrar comportamiento normal, atipico o incompleto.",
        )

        col_a, col_b = st.sidebar.columns(2)
        if col_a.button("Cargar ejemplo", use_container_width=True):
            st.session_state.df = _cargar_dataset_ejemplo(dataset_ejemplo)
            st.sidebar.success(f"Ejemplo cargado: {dataset_ejemplo}.")

        filas_objetivo = int(
            col_b.number_input(
                "Filas",
                min_value=2,
                max_value=100,
                value=max(2, len(st.session_state.df)),
                step=1,
                help="Cantidad de filas visibles para captura manual.",
                label_visibility="collapsed",
            )
        )

        # Ajusta tamaño de la tabla de edicion segun el control de filas.
        if filas_objetivo != len(st.session_state.df):
            base = pd.DataFrame(st.session_state.df).copy()
            if filas_objetivo > len(base):
                faltantes = filas_objetivo - len(base)
                extra = pd.DataFrame({"x": [0.0] * faltantes, "y": [0.0] * faltantes})
                st.session_state.df = pd.concat([base, extra], ignore_index=True)
            else:
                st.session_state.df = base.head(filas_objetivo).reset_index(drop=True)

        df_editor = pd.DataFrame(st.session_state.df).copy()
        df_editor.index = range(1, len(df_editor) + 1)

        # Editor principal de datos. El indice visual inicia en 1 para el usuario.
        df_editado = st.sidebar.data_editor(
            df_editor,
            use_container_width=True,
            # Usamos filas fijas para evitar conflictos con el control "Filas"
            # que podian descartar la primera edicion al presionar Enter.
            num_rows="fixed",
            column_config={
                "x": st.column_config.NumberColumn("X", format="%.4f"),
                "y": st.column_config.NumberColumn("Y", format="%.4f"),
            },
            key="editor_datos",
        )

        st.session_state.df = pd.DataFrame(df_editado).reset_index(drop=True)

        st.sidebar.markdown(
            '<div class="manual-help">Tip: tambien puedes pegar pares como <b>1,2</b> en cada linea.</div>',
            unsafe_allow_html=True,
        )

        # Entrada alternativa por pegado rapido de pares x,y.
        pares_texto = st.sidebar.text_area(
            "Pegado rapido (x,y por linea)",
            value="",
            height=110,
            placeholder="1,2\n2,3.5\n3,5",
        )
        if st.sidebar.button("Importar pares", use_container_width=True):
            try:
                st.session_state.df = _parsear_pares_texto(pares_texto)
                st.sidebar.success("Pares importados correctamente.")
            except Exception as exc:
                st.sidebar.error(f"No se pudieron importar los pares: {exc}")
    else:
        # Flujo de carga por CSV con normalizacion automatica.
        archivo = st.sidebar.file_uploader("Sube un archivo CSV", type=["csv"])
        st.sidebar.caption("Se tomaran las dos primeras columnas numericas como x e y.")
        if archivo is not None:
            try:
                df_csv = pd.read_csv(archivo)
                df_normalizado, reporte = _normalizar_dataframe(df_csv)
                st.session_state.df = df_normalizado
                st.session_state.reporte_limpieza = reporte
                st.sidebar.success("CSV cargado correctamente.")
            except Exception as exc:
                st.sidebar.error(f"No fue posible cargar el CSV: {exc}")

    # Secciones principales de trabajo.
    tabs = st.tabs(
        [
            "Resumen Ejecutivo",
            "Datos",
            "Calculo Paso a Paso",
            "Visualizacion",
            "Comparacion de Metodos",
            "Prediccion",
            "Manual de Usuario",
        ]
    )

    try:
        # Normaliza y valida datos antes de cualquier calculo.
        df, reporte_limpieza = _normalizar_dataframe(pd.DataFrame(st.session_state.df))
        st.session_state.reporte_limpieza = reporte_limpieza

        pesos: list[float] | None = None
        if modo == "ponderado":
            # Genera pesos segun la estrategia seleccionada por el usuario.
            if estrategia_pesos == "Uniformes":
                pesos = [1.0] * len(df)
            elif estrategia_pesos == "Mayor peso a datos recientes":
                pesos = np.linspace(1.0, 2.5, num=len(df)).tolist()
            else:
                if pesos_custom is None:
                    raise ValueError(
                        "Para pesos manuales debes escribir un valor por linea."
                    )
                if len(pesos_custom) != len(df):
                    raise ValueError(
                        "La cantidad de pesos manuales debe ser igual al numero de filas."
                    )
                pesos = pesos_custom

        resultado = calcular_recta_minimos_cuadrados(df["x"], df["y"], modo=modo, pesos=pesos)
        residuos = calcular_residuos(df["x"], df["y"], resultado)
        tabla_detallada = _tabla_detallada(df, resultado)
    except Exception as exc:
        # Si falla la validacion o el ajuste, se muestra el error en todas las pestanas.
        for t in tabs:
            with t:
                st.error(f"Error de datos: {exc}")
        return

    # Pestana 1: resumen ejecutivo del modelo.
    with tabs[0]:
        st.markdown('<div class="bloque">', unsafe_allow_html=True)
        st.subheader("Resultados Clave")
        _mostrar_kpi(resultado)
        _mostrar_reporte_limpieza(reporte_limpieza)
        st.caption(f"Modo de ajuste utilizado: {resultado.modo_usado}")
        st.markdown(
            f"""
            **Modelo obtenido:** $y = {resultado.pendiente:.4f}x + {resultado.intercepto:.4f}$

            **Interpretacion rapida:**
            - Por cada unidad que aumenta $x$, la variable $y$ cambia en aproximadamente **{resultado.pendiente:.4f}** unidades.
            - El modelo explica el **{resultado.r2 * 100:.2f}%** de la variabilidad observada.
            - El error absoluto medio es **{resultado.mae:.4f}** y el error cuadratico medio es **{resultado.mse:.4f}**.
            """
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("x promedio", f"{resultado.x_media:.4f}")
        c2.metric("y promedio", f"{resultado.y_media:.4f}")
        c3.metric("Correlacion", f"{resultado.correlacion:.4f}")
        c4.metric("Outliers MAD", resultado.outliers_detectados)

        if resultado.outliers_detectados > 0:
            st.warning(
                "Se detectaron posibles valores atipicos. Puedes comparar con el modo robusto para mayor estabilidad."
            )

        reporte_md = _reporte_markdown(resultado, reporte_limpieza, _comparar_metodos(df, pesos))

        st.download_button(
            "Descargar resumen del modelo",
            data=_df_a_csv(_resumen_exportable(resultado, reporte_limpieza, resultado.modo_usado)),
            file_name="resumen_modelo_minimos_cuadrados.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            "Descargar reporte Markdown",
            data=reporte_md.encode("utf-8"),
            file_name="reporte_ejecutivo_minimos_cuadrados.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Pestana 2: datos y sumatorias para auditoria del calculo.
    with tabs[1]:
        st.markdown('<div class="bloque">', unsafe_allow_html=True)
        st.subheader("Conjunto de Datos de Trabajo")
        st.dataframe(tabla_detallada, use_container_width=True, hide_index=True)
        sumatorias_df = pd.DataFrame(
            {
                "Concepto": [
                    "n",
                    "Σx",
                    "Σy",
                    "Σx*y",
                    "Σx^2",
                    "Σy^2",
                    "Σ(y-yest)^2 = SSE",
                    "Σ(yest-yprom)^2 = SSR",
                    "Σ(y-yprom)^2 = SST",
                ],
                "Valor": [
                    resultado.n,
                    resultado.suma_x,
                    resultado.suma_y,
                    resultado.suma_xy,
                    resultado.suma_x2,
                    resultado.suma_y2,
                    resultado.sse,
                    resultado.ssr,
                    resultado.sst,
                ],
            }
        )
        st.markdown("**Sumatorias y totales del modelo**")
        st.dataframe(sumatorias_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Descargar tabla de calculo",
            data=_df_a_csv(tabla_detallada),
            file_name="tabla_calculo_minimos_cuadrados.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.info(
            "La tabla incluye exactamente las columnas solicitadas para auditoria completa:"
            " x, y, x*y, x^2, yest, y-yest, (y-yest)^2, yest-yprom, (yest-yprom)^2."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Pestana 3: desarrollo matematico y metricas avanzadas.
    with tabs[2]:
        st.markdown('<div class="bloque">', unsafe_allow_html=True)
        st.subheader("Desarrollo Matematico")
        st.markdown(
            """
            <div class="formula-grid">
                <div class="formula-card">
                    <div class="formula-title"><span class="step-badge">Paso 1</span>Modelo lineal</div>
                    <div class="formula-help">Relacion entre variable explicativa y respuesta.</div>
                </div>
                <div class="formula-card">
                    <div class="formula-title"><span class="step-badge">Paso 2</span>Estimacion de parametros</div>
                    <div class="formula-help">Se calcula pendiente e intercepto segun el modo de ajuste.</div>
                </div>
                <div class="formula-card">
                    <div class="formula-title"><span class="step-badge">Paso 3</span>Evaluacion del ajuste</div>
                    <div class="formula-help">Se revisan SSE, SSR, SST, R² y residuos.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="stunning-note">Cada operacion se presenta en un bloque independiente para facilitar lectura, validacion y exposicion tecnica.</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="formula-card">', unsafe_allow_html=True)
        st.markdown('<div class="formula-title"><span class="step-badge">Bloque A</span>Formulacion base</div>', unsafe_allow_html=True)
        if resultado.modo_usado == "forzar_origen":
            st.latex(r"m = \frac{\sum xy}{\sum x^2}")
            st.latex(r"\hat{y} = mx")
        elif resultado.modo_usado == "ponderado":
            st.latex(r"m = \frac{\sum w_i(x_i-\bar{x}_w)(y_i-\bar{y}_w)}{\sum w_i(x_i-\bar{x}_w)^2}")
            st.latex(r"b = \bar{y}_w - m\bar{x}_w")
        else:
            st.latex(r"m = \frac{n\sum xy - (\sum x)(\sum y)}{n\sum x^2 - (\sum x)^2}")
            st.latex(r"b = \bar{y} - m\bar{x}")
        st.latex(r"\hat{y} = mx + b")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="formula-card">', unsafe_allow_html=True)
        st.markdown('<div class="formula-title"><span class="step-badge">Bloque B</span>Definiciones clave</div>', unsafe_allow_html=True)
        st.markdown("**Definicion breve de cada dato clave**")
        st.markdown(
            """
- $a_1$ o $m$: pendiente de la recta; indica cuanto cambia $y$ por cada unidad de $x$.
- $a_0$ o $b$: intercepto; valor estimado de $y$ cuando $x=0$.
- $y_{est}$: valor estimado por el modelo para cada observacion.
- $e_i = y_i - y_{est,i}$: residuo o error de prediccion.
- $SSE = \\sum (y-y_{est})^2$: suma de cuadrados del error.
- $SSR = \\sum (y_{est}-\\bar{y})^2$: suma de cuadrados explicada por la regresion.
- $SST = \\sum (y-\\bar{y})^2$: variacion total de $y$.
- $S_{y/x}=\\sqrt{\\frac{SSE}{n-2}}$: error estandar de estimacion.
- $r$: coeficiente de correlacion lineal.
- $\\gamma$: coeficiente de determinacion ($\\gamma = R^2$).
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="formula-card">', unsafe_allow_html=True)
        st.markdown('<div class="formula-title"><span class="step-badge">Bloque C</span>Sustitucion numerica paso a paso</div>', unsafe_allow_html=True)
        st.markdown("**Sustitucion numerica paso a paso**")
        if resultado.modo_usado == "clasico":
            numerador_m = resultado.n * resultado.suma_xy - (resultado.suma_x * resultado.suma_y)
            denominador_m = resultado.n * resultado.suma_x2 - (resultado.suma_x**2)
            st.caption("Caso clasico de minimos cuadrados.")
            st.latex(
                rf"a_1 = \frac{{n\sum xy-(\sum x)(\sum y)}}{{n\sum x^2-(\sum x)^2}}"
            )
            st.latex(
                rf"a_1 = \frac{{({resultado.n:.0f})({resultado.suma_xy:.6f})-({resultado.suma_x:.6f})({resultado.suma_y:.6f})}}{{({resultado.n:.0f})({resultado.suma_x2:.6f})-({resultado.suma_x:.6f})^2}}"
            )
            st.latex(
                rf"a_1 = \frac{{{numerador_m:.6f}}}{{{denominador_m:.6f}}} = {resultado.a1:.6f}"
            )
            st.latex(r"a_0 = \bar{y} - a_1\bar{x}")
            st.latex(
                rf"a_0 = {resultado.y_media:.6f} - ({resultado.a1:.6f})({resultado.x_media:.6f}) = {resultado.a0:.6f}"
            )
        elif resultado.modo_usado == "forzar_origen":
            st.caption("Caso forzado al origen, por lo tanto a0 = 0.")
            st.latex(r"a_1 = \frac{\sum xy}{\sum x^2}")
            st.latex(
                rf"a_1 = \frac{{{resultado.suma_xy:.6f}}}{{{resultado.suma_x2:.6f}}} = {resultado.a1:.6f}"
            )
            st.latex(r"a_0 = 0")
        elif resultado.modo_usado == "ponderado":
            st.caption(
                "Caso ponderado: se usan medias ponderadas y pesos por observacion."
            )
            if pesos is not None:
                w = np.asarray(pesos, dtype=float)
                x_np = df["x"].to_numpy(dtype=float)
                y_np = df["y"].to_numpy(dtype=float)
                suma_w = float(np.sum(w))
                xw = float(np.sum(w * x_np) / suma_w)
                yw = float(np.sum(w * y_np) / suma_w)
                num_w = float(np.sum(w * (x_np - xw) * (y_np - yw)))
                den_w = float(np.sum(w * (x_np - xw) ** 2))
                st.latex(r"\bar{x}_w = \frac{\sum w_ix_i}{\sum w_i},\quad \bar{y}_w = \frac{\sum w_iy_i}{\sum w_i}")
                st.latex(rf"\bar{{x}}_w = {xw:.6f},\quad \bar{{y}}_w = {yw:.6f}")
                st.latex(r"a_1 = \frac{\sum w_i(x_i-\bar{x}_w)(y_i-\bar{y}_w)}{\sum w_i(x_i-\bar{x}_w)^2}")
                st.latex(rf"a_1 = \frac{{{num_w:.6f}}}{{{den_w:.6f}}} = {resultado.a1:.6f}")
                st.latex(r"a_0 = \bar{y}_w-a_1\bar{x}_w")
                st.latex(rf"a_0 = {yw:.6f} - ({resultado.a1:.6f})({xw:.6f}) = {resultado.a0:.6f}")
        else:
            st.caption(
                "Caso robusto Theil-Sen: la pendiente se estima con la mediana de pendientes entre pares de puntos."
            )
            st.latex(r"a_1 = \mathrm{mediana}\left(\frac{y_j-y_i}{x_j-x_i}\right),\ i<j")
            st.latex(r"a_0 = \mathrm{mediana}(y_i-a_1x_i)")
            st.latex(rf"a_1 = {resultado.a1:.6f},\quad a_0 = {resultado.a0:.6f}")

        st.latex(r"\hat{y} = a_0 + a_1x")
        st.latex(rf"\hat{{y}} = {resultado.a0:.6f} + ({resultado.a1:.6f})x")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="formula-card">', unsafe_allow_html=True)
        st.markdown('<div class="formula-title"><span class="step-badge">Bloque D</span>Bondad de ajuste y dispersion</div>', unsafe_allow_html=True)
        st.markdown("**Bondad de ajuste y dispersion**")
        st.latex(r"SSE = \sum (y-\hat{y})^2")
        st.latex(rf"SSE = {resultado.sse:.6f}")
        st.latex(r"SSR = \sum (\hat{y}-\bar{y})^2")
        st.latex(rf"SSR = {resultado.ssr:.6f}")
        st.latex(r"SST = \sum (y-\bar{y})^2")
        st.latex(rf"SST = {resultado.sst:.6f}")
        st.latex(r"R^2 = \gamma = \frac{SSR}{SST} = 1-\frac{SSE}{SST}")
        st.latex(
            rf"\gamma = \frac{{{resultado.ssr:.6f}}}{{{resultado.sst:.6f}}} = {resultado.gamma:.6f}"
        )
        st.latex(r"r = \mathrm{sign}(a_1)\sqrt{R^2}")
        st.latex(rf"r = {resultado.correlacion:.6f}")

        st.markdown("**Operaciones inferenciales organizadas**")
        op_col_1, op_col_2 = st.columns(2)

        with op_col_1:
            st.markdown('<div class="operacion-card">', unsafe_allow_html=True)
            st.markdown('<div class="formula-title"><span class="step-badge">Op 1</span>Error estandar de estimacion</div>', unsafe_allow_html=True)
            if resultado.n > 2:
                st.latex(r"S_{y/x} = \sqrt{\frac{SSE}{n-2}}")
                st.latex(
                    rf"S_{{y/x}} = \sqrt{{\frac{{{resultado.sse:.6f}}}{{{resultado.n:.0f}-2}}}} = {_fmt(resultado.syx)}"
                )
            else:
                st.markdown('<div class="formula-help">No definido para n <= 2.</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="operacion-card">', unsafe_allow_html=True)
            st.markdown('<div class="formula-title"><span class="step-badge">Op 2</span>Error estandar del intercepto</div>', unsafe_allow_html=True)
            st.latex(r"SE(a_0)=S_{y/x}\sqrt{\frac{1}{n}+\frac{\bar{x}^2}{\sum(x-\bar{x})^2}}")
            st.latex(rf"SE(a_0) = {_fmt(resultado.se_a0)}")
            st.markdown("</div>", unsafe_allow_html=True)

        with op_col_2:
            st.markdown('<div class="operacion-card">', unsafe_allow_html=True)
            st.markdown('<div class="formula-title"><span class="step-badge">Op 3</span>Error estandar de la pendiente</div>', unsafe_allow_html=True)
            st.latex(r"SE(a_1)=\frac{S_{y/x}}{\sqrt{\sum(x-\bar{x})^2}}")
            st.latex(rf"SE(a_1) = {_fmt(resultado.se_a1)}")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="operacion-card">', unsafe_allow_html=True)
            st.markdown('<div class="formula-title"><span class="step-badge">Op 4</span>Pruebas t y F</div>', unsafe_allow_html=True)
            st.latex(r"t_{a_1}=\frac{a_1}{SE(a_1)},\quad t_{a_0}=\frac{a_0}{SE(a_0)}")
            st.latex(rf"t_{{a_1}} = {_fmt(resultado.t_a1)},\quad t_{{a_0}} = {_fmt(resultado.t_a0)}")
            st.latex(r"F=\frac{SSR/1}{SSE/(n-2)}")
            st.latex(rf"F = {_fmt(resultado.f_regresion)}")
            st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="formula-card">', unsafe_allow_html=True)
        st.markdown('<div class="formula-title"><span class="step-badge">Bloque E</span>Chequeo ANOVA</div>', unsafe_allow_html=True)
        st.markdown("**Chequeo de identidad ANOVA**")
        st.latex(r"SST \approx SSR + SSE")
        st.latex(
            rf"{resultado.sst:.6f} \approx {resultado.ssr:.6f} + {resultado.sse:.6f} = {(resultado.ssr + resultado.sse):.6f}"
        )
        st.markdown("</div>", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("n", resultado.n)
        c1.metric("Σx", f"{resultado.suma_x:.4f}")
        c1.metric("Σy", f"{resultado.suma_y:.4f}")

        c2.metric("Σxy", f"{resultado.suma_xy:.4f}")
        c2.metric("Σx²", f"{resultado.suma_x2:.4f}")
        c2.metric("x media", f"{resultado.x_media:.4f}")

        c3.metric("y media", f"{resultado.y_media:.4f}")
        c3.metric("Pendiente m", f"{resultado.pendiente:.4f}")
        c3.metric("Intercepto b", f"{resultado.intercepto:.4f}")

        c4, c5, c6 = st.columns(3)
        c4.metric("MAE", f"{resultado.mae:.4f}")
        c4.metric("RMSE", f"{resultado.rmse:.4f}")
        c4.metric("S_y/x", _fmt(resultado.syx, 4))
        c5.metric("MSE", f"{resultado.mse:.4f}")
        c5.metric("Error medio", f"{resultado.error_medio:.4f}")
        c5.metric("Gamma (R²)", f"{resultado.gamma:.4f}")
        c6.metric("Var(x)", f"{resultado.varianza_x:.4f}")
        c6.metric("Var(y)", f"{resultado.varianza_y:.4f}")
        c6.metric("r", f"{resultado.correlacion:.4f}")

        c7, c8, c9 = st.columns(3)
        c7.metric("a0 (intercepto)", f"{resultado.a0:.4f}")
        c7.metric("a1 (pendiente)", f"{resultado.a1:.4f}")
        c8.metric("SSE", f"{resultado.sse:.4f}")
        c8.metric("SSR", f"{resultado.ssr:.4f}")
        c9.metric("SST", f"{resultado.sst:.4f}")
        c9.metric("Coef. no determinacion", f"{resultado.coef_no_determinacion:.4f}")

        st.markdown("**Tabla auxiliar de calculo**")
        st.dataframe(tabla_detallada, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Pestana 4: visualizacion grafica.
    with tabs[3]:
        st.markdown('<div class="bloque">', unsafe_allow_html=True)
        st.subheader("Graficas Interactivas")
        st.plotly_chart(
            _figura_ajuste(df, resultado.pendiente, resultado.intercepto),
            use_container_width=True,
        )
        st.plotly_chart(_figura_residuos(df, residuos), use_container_width=True)
        st.plotly_chart(_figura_diagnostico_residuos(resultado), use_container_width=True)
        st.download_button(
            "Descargar residuos",
            data=_df_a_csv(_resumen_residuos(resultado, df)),
            file_name="residuos_minimos_cuadrados.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Pestana 5: comparacion entre metodos de ajuste.
    with tabs[4]:
        st.markdown('<div class="bloque">', unsafe_allow_html=True)
        st.subheader("Comparacion de Metodos")
        comparacion = _comparar_metodos(df, pesos)
        st.dataframe(comparacion, use_container_width=True, hide_index=True)
        st.info(
            "Clasico es la referencia general, ponderado conviene cuando algunas observaciones pesan mas y robusto es util con outliers o ruido fuerte."
        )
        st.download_button(
            "Descargar comparacion",
            data=_df_a_csv(comparacion),
            file_name="comparacion_metodos_minimos_cuadrados.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Pestana 6: prediccion puntual y alerta de extrapolacion.
    with tabs[5]:
        st.markdown('<div class="bloque">', unsafe_allow_html=True)
        st.subheader("Prediccion con el Modelo")
        x_nuevo = st.number_input("Ingresa un valor de X", value=float(df["x"].mean()), step=0.5)
        y_estimado = predecir(resultado, x_nuevo)
        x_min = float(df["x"].min())
        x_max = float(df["x"].max())

        st.success(f"Para x = {x_nuevo:.2f}, el modelo estima y = {y_estimado:.4f}")
        if x_nuevo < x_min or x_nuevo > x_max:
            st.warning(
                f"Estas extrapolando fuera del rango observado [{x_min:.2f}, {x_max:.2f}]."
            )
        st.caption(
            "Recuerda: una prediccion confiable suele estar dentro del rango observado de los datos."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Pestana 7: manual de uso y explicacion conceptual.
    with tabs[6]:
        st.markdown('<div class="bloque">', unsafe_allow_html=True)
        st.subheader("Manual de Usuario")
        st.write(
            "Esta seccion explica el funcionamiento del programa y el uso correcto del metodo"
            " de minimos cuadrados para que cualquier usuario pueda replicar y validar los resultados."
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(
                """
                <div class="manual-card">
                    <h4>1. Carga de datos</h4>
                    <p>
                        Usa la barra lateral para elegir fuente <b>Manual</b> o <b>CSV</b>.
                        En modo manual puedes editar tabla, definir filas o pegar pares x,y.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                """
                <div class="manual-card">
                    <h4>2. Validacion automatica</h4>
                    <p>
                        El sistema verifica cantidad minima de datos, ausencia de NaN,
                        igual longitud entre x e y, variabilidad suficiente en x y
                        protecciones para valores infinitos o pesos invalidos.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                """
                <div class="manual-card">
                    <h4>3. Resultados del modelo</h4>
                    <p>
                        Se calculan pendiente m, intercepto b, R², gamma, r, S_y/x,
                        errores (MAE/MSE/RMSE), outliers MAD, tabla auxiliar,
                        recta ajustada y residuos.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### Formulas principales del metodo")
        st.latex(r"\hat{y} = a_0 + a_1x")
        st.caption("Recta estimada: predice y para cada valor de x.")

        st.latex(r"a_1 = \frac{n\sum x_i y_i - (\sum x_i)(\sum y_i)}{n\sum x_i^2 - (\sum x_i)^2}")
        st.caption("a1 es la pendiente: cambio promedio de y por cada unidad que aumenta x.")

        st.latex(r"a_0 = \bar{y} - a_1\bar{x}")
        st.caption("a0 es el intercepto: valor esperado de y cuando x = 0.")

        st.latex(r"SSE = \sum (y_i-\hat{y}_i)^2,\quad SSR = \sum (\hat{y}_i-\bar{y})^2,\quad SST = \sum (y_i-\bar{y})^2")
        st.caption("Descomposicion de variabilidad: SST ≈ SSR + SSE.")

        st.latex(r"RMSE = \sqrt{\frac{1}{n}\sum (y_i-\hat{y}_i)^2}")
        st.caption("RMSE mide el error tipico de prediccion en las mismas unidades de y.")

        st.latex(r"S_{y/x} = \sqrt{\frac{SSE}{n-2}}")
        st.caption("S_y/x es el error estandar de estimacion para regresion lineal simple.")

        st.latex(r"\gamma = R^2 = 1 - \frac{SSE}{SST},\quad r = \mathrm{sign}(a_1)\sqrt{R^2}")
        st.caption("gamma/R² indica proporcion explicada por el modelo y r la fuerza lineal de asociacion.")

        st.latex(r"\sum y_i^2")
        st.caption("La sumatoria de y al cuadrado se expresa en LaTeX como \\(\\sum y_i^2\\), util para varios desarrollos algebraicos.")

        st.markdown("### Glosario rapido de terminos")
        st.markdown(
            """
1. **RMSE**: raiz del error cuadratico medio; cuanto menor, mejor ajuste promedio.
2. **MAE**: error absoluto medio; promedio de desviaciones absolutas sin elevar al cuadrado.
3. **MSE**: error cuadratico medio; penaliza mas los errores grandes.
4. **Outliers MAD**: observaciones atipicas detectadas por desviacion absoluta mediana (metodo robusto).
5. **SSE**: suma de cuadrados del error, variacion no explicada por el modelo.
6. **SSR**: suma de cuadrados de la regresion, variacion explicada por el modelo.
7. **SST**: suma total de cuadrados, variacion total observada en y.
8. **R² o gamma**: proporcion de variabilidad de y explicada por x.
9. **r**: correlacion lineal de Pearson entre x e y, en rango [-1, 1].
10. **S_y/x**: error estandar de estimacion del modelo lineal.
            """
        )

        st.markdown("### Uso del metodo de minimos cuadrados")

        st.markdown("""
1. Ingresar los pares $(x, y)$ y revisar la pestaña Datos.
2. Verificar en Calculo Paso a Paso los valores $\\Sigma x$, $\\Sigma y$, $\\Sigma xy$, $\\Sigma x^2$ y $\\Sigma y^2$.
3. Confirmar el modelo obtenido en Resumen Ejecutivo.
4. Analizar el ajuste en Visualizacion: la recta debe representar bien la nube de puntos.
5. Revisar residuos: idealmente deben dispersarse alrededor de 0 sin patron fuerte.
6. Evaluar calidad con RMSE, R², r, S_y/x y outliers MAD.
7. Realizar predicciones en Prediccion, preferiblemente dentro del rango observado de $x$.
        """)

        st.markdown("### Modos de ajuste: como y cuando usar")
        st.markdown(
            """
    1. **Auto**: primer intento recomendado. Adapta el metodo al comportamiento del dataset.
    2. **Clasico**: usar cuando los puntos siguen tendencia lineal clara y los residuos no muestran atipicos fuertes.
    3. **Forzar al origen (b=0)**: usar en fenomenos donde el origen tiene significado fisico real (ejemplo: sin insumo, salida cero).
    4. **Ponderado**: usar cuando quieras priorizar observaciones concretas mediante pesos (manuales o por recencia).
    5. **Robusto (Theil-Sen)**: usar cuando detectes outliers MAD o dispersion irregular que deforme el ajuste clasico.
            """
        )

        st.warning(
            "Buenas practicas: evita extrapolar demasiado fuera del rango de x y recuerda"
            " que este modelo asume relacion lineal entre variables."
        )

        st.success(
            "Checklist rapido de validacion: datos limpios, formula explicada, R² interpretado,"
            " residuos revisados y prediccion justificada."
        )
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
