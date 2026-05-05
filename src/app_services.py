from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.minimos_cuadrados import calcular_recta_minimos_cuadrados


COLOR_ENFASIS = "#1f8a5b"
COLOR_ENFASIS_FUERTE = "#155f3f"
COLOR_ENFASIS_SUAVE = "rgba(31, 138, 91, 0.18)"
COLOR_ALERTA = "#c24b3a"


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"


@dataclass(frozen=True)
class ReporteLimpiezaDatos:
    """Resumen de la limpieza aplicada a la entrada del usuario."""

    filas_originales: int
    filas_validas: int
    filas_descartadas: int
    columnas_presentaron_na: tuple[str, ...]


def parsear_pares_texto(texto: str) -> pd.DataFrame:
    """Convierte texto multilinea x,y en un DataFrame valido para el modelo."""

    filas: list[dict[str, float]] = []
    for linea in texto.splitlines():
        linea_limpia = linea.strip()
        if not linea_limpia:
            continue
        partes = [p.strip() for p in linea_limpia.split(",")]
        if len(partes) != 2:
            raise ValueError(
                "Cada linea debe tener exactamente dos valores separados por coma: x,y"
            )
        filas.append({"x": float(partes[0]), "y": float(partes[1])})

    if len(filas) < 2:
        raise ValueError("Debes ingresar al menos 2 pares validos.")

    return pd.DataFrame(filas)


def parsear_pesos_texto(texto: str) -> list[float]:
    """Parsea pesos (uno por linea) para el modo de regresion ponderado."""

    pesos: list[float] = []
    for linea in texto.splitlines():
        linea_limpia = linea.strip()
        if not linea_limpia:
            continue
        pesos.append(float(linea_limpia))

    if not pesos:
        raise ValueError("Debes ingresar al menos un peso cuando usas el modo ponderado.")

    return pesos


def tabla_detallada(df: pd.DataFrame, resultado) -> pd.DataFrame:
    """Construye la tabla extendida con columnas de calculo y diagnostico."""

    tabla = df.copy()
    tabla["x*y"] = tabla["x"] * tabla["y"]
    tabla["x^2"] = tabla["x"] ** 2
    tabla["yest"] = resultado.y_estimado
    tabla["y-yest"] = tabla["y"] - tabla["yest"]
    tabla["(y-yest)^2"] = tabla["y-yest"] ** 2
    tabla["yest-yprom"] = tabla["yest"] - resultado.y_media
    tabla["(yest-yprom)^2"] = tabla["yest-yprom"] ** 2
    return tabla[[
        "x",
        "y",
        "x*y",
        "x^2",
        "yest",
        "y-yest",
        "(y-yest)^2",
        "yest-yprom",
        "(yest-yprom)^2",
    ]]


def fmt(valor: float, decimales: int = 6) -> str:
    """Formatea valores numericos; evita mostrar NaN/inf en la interfaz."""

    if valor is None or not np.isfinite(valor):
        return "No definido"
    return f"{valor:.{decimales}f}"


def datos_por_defecto() -> pd.DataFrame:
    """Devuelve el dataset base usado como ejemplo rapido."""

    return pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6, 7, 8],
            "y": [2.4, 3.1, 4.2, 4.8, 5.9, 6.5, 7.1, 8.4],
        }
    )


def normalizar_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, ReporteLimpiezaDatos]:
    """Normaliza estructura y tipos para dejar un DataFrame con columnas x e y."""

    filas_originales = len(df)
    if df.shape[1] < 2:
        raise ValueError("El archivo debe tener al menos dos columnas numericas.")

    df = df.copy()
    primeras = list(df.columns[:2])
    df = df[primeras].rename(columns={primeras[0]: "x", primeras[1]: "y"})
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    columnas_presentaron_na = tuple(
        columna for columna in ("x", "y") if df[columna].isna().any()
    )
    df = df.dropna().reset_index(drop=True)

    if len(df) < 2:
        raise ValueError("Luego de limpiar datos, quedan menos de 2 registros validos.")

    reporte = ReporteLimpiezaDatos(
        filas_originales=filas_originales,
        filas_validas=len(df),
        filas_descartadas=filas_originales - len(df),
        columnas_presentaron_na=columnas_presentaron_na,
    )
    return df, reporte


def mostrar_reporte_limpieza(reporte: ReporteLimpiezaDatos) -> None:
    """Muestra un resumen breve de la limpieza de datos aplicada."""

    if reporte.filas_descartadas == 0:
        st.info(
            f"Los datos se cargaron sin descartes: {reporte.filas_validas} filas listas para el ajuste."
        )
        return

    columnas = ", ".join(reporte.columnas_presentaron_na) if reporte.columnas_presentaron_na else "x/y"
    st.warning(
        "Se descartaron "
        f"{reporte.filas_descartadas} de {reporte.filas_originales} filas por valores no numericos o vacios "
        f"en las columnas {columnas}. El ajuste se hizo con {reporte.filas_validas} filas validas."
    )


def resumen_exportable(resultado, reporte_limpieza: ReporteLimpiezaDatos, modo: str) -> pd.DataFrame:
    """Genera un resumen compacto para descargar como CSV."""

    return pd.DataFrame(
        {
            "Concepto": [
                "Modo de ajuste",
                "Pendiente (m)",
                "Intercepto (b)",
                "R2",
                "RMSE",
                "MAE",
                "Error medio",
                "n",
                "Filas originales",
                "Filas validas",
                "Filas descartadas",
                "Columnas con NA",
            ],
            "Valor": [
                modo,
                resultado.pendiente,
                resultado.intercepto,
                resultado.r2,
                resultado.rmse,
                resultado.mae,
                resultado.error_medio,
                resultado.n,
                reporte_limpieza.filas_originales,
                reporte_limpieza.filas_validas,
                reporte_limpieza.filas_descartadas,
                ", ".join(reporte_limpieza.columnas_presentaron_na) or "Sin NA",
            ],
        }
    )


def df_a_csv(df: pd.DataFrame) -> bytes:
    """Convierte un DataFrame a CSV en bytes listo para descarga."""

    return df.to_csv(index=False).encode("utf-8")


def cargar_dataset_ejemplo(nombre: str) -> pd.DataFrame:
    """Carga un dataset de ejemplo desde la carpeta data."""

    if nombre == "Base (interno)":
        return datos_por_defecto()

    mapa_archivos = {
        "Limpio": DATA_DIR / "ejemplo_limpio.csv",
        "Con outliers": DATA_DIR / "ejemplo_outliers.csv",
        "Con incompletos": DATA_DIR / "ejemplo_incompletos.csv",
    }
    ruta = mapa_archivos[nombre]
    return pd.read_csv(ruta)


def comparar_metodos(df: pd.DataFrame, pesos: list[float] | None = None) -> pd.DataFrame:
    """Compara clasico, ponderado y robusto sobre el mismo conjunto de datos."""

    comparaciones: list[dict[str, object]] = []
    pesos_ponderados = pesos if pesos is not None else [1.0] * len(df)

    escenarios = [
        ("Clasico", "clasico", None, "Referencia base del ajuste lineal simple."),
        (
            "Ponderado",
            "ponderado",
            pesos_ponderados,
            "Conviene cuando algunas observaciones deben pesar mas.",
        ),
        (
            "Robusto (Theil-Sen)",
            "robusto_theil_sen",
            None,
            "Conviene cuando hay outliers o ruido fuerte.",
        ),
    ]

    for nombre, modo, pesos_locales, comentario in escenarios:
        try:
            resultado = calcular_recta_minimos_cuadrados(df["x"], df["y"], modo=modo, pesos=pesos_locales)
            comparaciones.append(
                {
                    "Metodo": nombre,
                    "Pendiente": resultado.pendiente,
                    "Intercepto": resultado.intercepto,
                    "R2": resultado.r2,
                    "RMSE": resultado.rmse,
                    "Comentario": comentario,
                }
            )
        except Exception as exc:
            comparaciones.append(
                {
                    "Metodo": nombre,
                    "Pendiente": np.nan,
                    "Intercepto": np.nan,
                    "R2": np.nan,
                    "RMSE": np.nan,
                    "Comentario": f"No se pudo calcular: {exc}",
                }
            )

    return pd.DataFrame(comparaciones)


def resumen_residuos(resultado, df: pd.DataFrame) -> pd.DataFrame:
    """Construye una tabla exportable con residuos y valores estimados."""

    return pd.DataFrame(
        {
            "x": df["x"],
            "y_observado": df["y"],
            "y_estimado": resultado.y_estimado,
            "residuo": resultado.residuos,
        }
    )


def reporte_markdown(
    resultado,
    reporte_limpieza: ReporteLimpiezaDatos,
    comparacion: pd.DataFrame,
) -> str:
    """Genera un reporte ejecutivo en Markdown listo para descargar."""

    columnas = ", ".join(reporte_limpieza.columnas_presentaron_na) if reporte_limpieza.columnas_presentaron_na else "Sin NA"
    mejor_metodo = comparacion.sort_values("R2", ascending=False).iloc[0]
    conclusion = (
        "El ajuste es fuerte y estable."
        if resultado.r2 >= 0.85
        else "El ajuste es util, pero conviene revisar linealidad y posibles outliers."
    )

    return f"""# Reporte Ejecutivo - Recta de Minimos Cuadrados

## Resumen del modelo

- Modo de ajuste actual: {resultado.modo_usado}
- Modelo estimado: y = {resultado.pendiente:.6f}x + {resultado.intercepto:.6f}
- R2: {resultado.r2:.6f}
- RMSE: {resultado.rmse:.6f}
- MAE: {resultado.mae:.6f}
- Error medio: {resultado.error_medio:.6f}
- Outliers detectados por MAD: {resultado.outliers_detectados}

## Calidad de datos

- Filas originales: {reporte_limpieza.filas_originales}
- Filas validas: {reporte_limpieza.filas_validas}
- Filas descartadas: {reporte_limpieza.filas_descartadas}
- Columnas con valores no numericos o vacios: {columnas}

## Comparacion de metodos

- Mejor R2 observado: {mejor_metodo['Metodo']} ({float(mejor_metodo['R2']):.6f})
- Mejor RMSE observado: {comparacion.sort_values('RMSE', ascending=True).iloc[0]['Metodo']}

## Conclusiones

- {conclusion}
- Los residuos deben analizarse junto con la grafica de dispersion para decidir si el modelo lineal es suficiente.
- Si hay valores atipicos marcados, el modo robusto ofrece una alternativa mas estable.
"""


def figura_diagnostico_residuos(resultado) -> go.Figure:
    """Genera una grafica diagnostica de residuos frente a valores estimados."""

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=resultado.y_estimado,
            y=resultado.residuos,
            mode="markers",
            marker=dict(size=10, color=COLOR_ENFASIS, line=dict(width=1, color=COLOR_ENFASIS_FUERTE)),
            name="Residuo vs estimado",
        )
    )
    fig.add_hline(y=0.0, line_width=2, line_dash="dash", line_color=COLOR_ENFASIS_FUERTE)
    fig.update_layout(
        title="Diagnostico de residuos",
        xaxis_title="y estimado",
        yaxis_title="Residuo",
        template="plotly_white",
        height=420,
    )
    return fig


def figura_ajuste(df: pd.DataFrame, pendiente: float, intercepto: float) -> go.Figure:
    """Genera grafica de dispersion y recta ajustada."""

    x = df["x"]
    y = df["y"]
    y_linea = pendiente * x + intercepto
    resid_std = float(np.std(y - y_linea))
    banda = 1.96 * resid_std
    y_superior = y_linea + banda
    y_inferior = y_linea - banda

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker=dict(size=10, color=COLOR_ENFASIS, line=dict(width=1, color=COLOR_ENFASIS_FUERTE)),
            name="Datos observados",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y_superior,
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y_inferior,
            mode="lines",
            fill="tonexty",
            fillcolor=COLOR_ENFASIS_SUAVE,
            line=dict(width=0),
            name="Banda visual (±1.96σ)",
            hovertemplate="Banda de referencia<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y_linea,
            mode="lines",
            line=dict(width=3, color=COLOR_ENFASIS_FUERTE),
            name="Recta ajustada",
        )
    )

    fig.update_layout(
        title="Ajuste de la Recta de Minimos Cuadrados",
        xaxis_title="Variable X",
        yaxis_title="Variable Y",
        template="plotly_white",
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def figura_residuos(df: pd.DataFrame, residuos) -> go.Figure:
    """Genera grafica de residuos para inspeccion visual del error."""

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["x"],
            y=residuos,
            marker_color=[COLOR_ENFASIS if abs(r) <= np.std(residuos) else COLOR_ALERTA for r in residuos],
            name="Residuo",
        )
    )
    fig.add_hline(y=0.0, line_width=2, line_dash="dash", line_color=COLOR_ENFASIS_FUERTE)
    fig.update_layout(
        title="Analisis de Residuos",
        xaxis_title="Variable X",
        yaxis_title="y_real - y_estimado",
        template="plotly_white",
        height=420,
    )
    return fig
