from __future__ import annotations
"""Utilidades matematicas para regresion lineal simple por minimos cuadrados.

Este modulo concentra la logica numerica para:
- validar datos de entrada,
- calcular la recta y = mx + b,
- generar tabla auxiliar de calculo,
- obtener predicciones y residuos.
"""

from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np

ModoRegresion = Literal[
    "clasico",
    "forzar_origen",
    "ponderado",
    "robusto_theil_sen",
    "auto",
]


@dataclass
class ResultadoRegresion:
    """Resultado completo del ajuste lineal."""

    pendiente: float
    intercepto: float
    r2: float
    x_media: float
    y_media: float
    suma_x: float
    suma_y: float
    suma_xy: float
    suma_x2: float
    suma_y2: float
    n: int
    modo_usado: str
    y_estimado: np.ndarray
    residuos: np.ndarray
    mae: float
    mse: float
    rmse: float
    error_medio: float
    correlacion: float
    a0: float
    a1: float
    sse: float
    ssr: float
    sst: float
    syx: float
    gamma: float
    coef_no_determinacion: float
    se_a0: float
    se_a1: float
    t_a0: float
    t_a1: float
    f_regresion: float
    varianza_x: float
    varianza_y: float
    covarianza_xy: float
    outliers_detectados: int


@dataclass
class TablaCalculo:
    """Estructura auxiliar con columnas usadas en el calculo manual."""

    x: np.ndarray
    y: np.ndarray
    x_cuadrado: np.ndarray
    xy: np.ndarray


def _to_numpy(data: Iterable[float]) -> np.ndarray:
    """Convierte una secuencia a vector 1D de flotantes."""

    arreglo = np.asarray(list(data), dtype=float)
    if arreglo.ndim != 1:
        raise ValueError("Los datos deben ser un vector unidimensional.")
    return arreglo


def validar_datos(x: Iterable[float], y: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Valida consistencia minima para aplicar regresion lineal simple."""

    x_arr = _to_numpy(x)
    y_arr = _to_numpy(y)

    if len(x_arr) != len(y_arr):
        raise ValueError("x e y deben tener el mismo numero de elementos.")

    if len(x_arr) < 2:
        raise ValueError("Se necesitan al menos 2 pares de datos.")

    if np.isnan(x_arr).any() or np.isnan(y_arr).any():
        raise ValueError("No se permiten valores NaN.")

    if np.isinf(x_arr).any() or np.isinf(y_arr).any():
        raise ValueError("No se permiten valores infinitos.")

    if np.isclose(np.var(x_arr), 0.0):
        raise ValueError("x no puede ser constante; la pendiente seria indefinida.")

    return x_arr, y_arr


def _validar_pesos(pesos: Iterable[float], n: int) -> np.ndarray:
    """Valida vector de pesos para regresion ponderada."""

    w = _to_numpy(pesos)
    if len(w) != n:
        raise ValueError("La cantidad de pesos debe coincidir con la cantidad de datos.")
    if np.isnan(w).any() or np.isinf(w).any():
        raise ValueError("Los pesos no pueden contener NaN o infinitos.")
    if (w < 0).any():
        raise ValueError("Los pesos no pueden ser negativos.")
    if np.isclose(float(np.sum(w)), 0.0):
        raise ValueError("La suma de pesos no puede ser cero.")
    return w


def _detectar_outliers_mad(residuos: np.ndarray, umbral: float = 3.5) -> np.ndarray:
    """Marca outliers usando z-score modificado basado en MAD."""

    mediana = float(np.median(residuos))
    mad = float(np.median(np.abs(residuos - mediana)))
    if np.isclose(mad, 0.0):
        return np.zeros_like(residuos, dtype=bool)
    z_mod = 0.6745 * (residuos - mediana) / mad
    return np.abs(z_mod) > umbral


def _ajuste_clasico(x_arr: np.ndarray, y_arr: np.ndarray) -> tuple[float, float]:
    """Ajuste clasico por minimos cuadrados con intercepto libre."""

    n = len(x_arr)
    suma_x = float(np.sum(x_arr))
    suma_y = float(np.sum(y_arr))
    suma_xy = float(np.sum(x_arr * y_arr))
    suma_x2 = float(np.sum(x_arr**2))

    # Formula cerrada de la pendiente para regresion lineal simple.
    denominador = n * suma_x2 - suma_x**2
    if np.isclose(denominador, 0.0):
        raise ValueError("No se puede calcular la pendiente por division entre cero.")

    pendiente = (n * suma_xy - suma_x * suma_y) / denominador
    intercepto = (suma_y - pendiente * suma_x) / n
    return float(pendiente), float(intercepto)


def _ajuste_forzar_origen(x_arr: np.ndarray, y_arr: np.ndarray, w: np.ndarray | None) -> tuple[float, float]:
    """Ajuste lineal con restriccion b=0 (la recta pasa por el origen)."""

    if w is None:
        numerador = float(np.sum(x_arr * y_arr))
        denominador = float(np.sum(x_arr**2))
    else:
        numerador = float(np.sum(w * x_arr * y_arr))
        denominador = float(np.sum(w * (x_arr**2)))

    if np.isclose(denominador, 0.0):
        raise ValueError("No se puede forzar al origen: sum(x^2) es cero.")

    pendiente = numerador / denominador
    return float(pendiente), 0.0


def _ajuste_ponderado(x_arr: np.ndarray, y_arr: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Ajuste lineal ponderado usando medias y covarianza ponderadas."""

    suma_w = float(np.sum(w))
    x_media_w = float(np.sum(w * x_arr) / suma_w)
    y_media_w = float(np.sum(w * y_arr) / suma_w)

    x_c = x_arr - x_media_w
    y_c = y_arr - y_media_w

    numerador = float(np.sum(w * x_c * y_c))
    denominador = float(np.sum(w * (x_c**2)))

    if np.isclose(denominador, 0.0):
        raise ValueError("No se puede calcular la pendiente ponderada por division entre cero.")

    pendiente = numerador / denominador
    intercepto = y_media_w - pendiente * x_media_w
    return float(pendiente), float(intercepto)


def _ajuste_theil_sen(x_arr: np.ndarray, y_arr: np.ndarray) -> tuple[float, float]:
    """Ajuste robusto Theil-Sen para reducir impacto de valores atipicos."""

    n = len(x_arr)
    if n > 1200:
        # Proteccion de rendimiento para evitar explosiones O(n^2).
        indices = np.linspace(0, n - 1, num=1200, dtype=int)
        x_arr = x_arr[indices]
        y_arr = y_arr[indices]
        n = len(x_arr)

    # Calcula pendientes entre pares de puntos y usa su mediana.
    pendientes: list[float] = []
    for i in range(n - 1):
        dx = x_arr[i + 1 :] - x_arr[i]
        dy = y_arr[i + 1 :] - y_arr[i]
        mascara = ~np.isclose(dx, 0.0)
        if np.any(mascara):
            pendientes.extend((dy[mascara] / dx[mascara]).tolist())

    if not pendientes:
        raise ValueError("No hay suficientes pares de x distintos para ajuste robusto.")

    pendiente = float(np.median(np.asarray(pendientes, dtype=float)))
    intercepto = float(np.median(y_arr - pendiente * x_arr))
    return pendiente, intercepto


def _escoger_modo_auto(x_arr: np.ndarray, y_arr: np.ndarray) -> str:
    """Selecciona automaticamente un modo segun outliers y forma de los datos."""

    pendiente, intercepto = _ajuste_clasico(x_arr, y_arr)
    y_est = pendiente * x_arr + intercepto
    residuos = y_arr - y_est
    outliers = _detectar_outliers_mad(residuos)
    ratio_outliers = float(np.mean(outliers))

    max_abs_y = float(np.max(np.abs(y_arr))) if len(y_arr) else 0.0
    if max_abs_y == 0.0:
        max_abs_y = 1.0

    # Si hay muchos outliers, se prioriza un metodo robusto.
    if ratio_outliers >= 0.2:
        return "robusto_theil_sen"

    # Si el intercepto es cercano a 0 y el dominio es no negativo, puede convenir forzar origen.
    if np.all(x_arr >= 0) and np.all(y_arr >= 0) and abs(intercepto) <= 0.05 * max_abs_y:
        return "forzar_origen"

    return "clasico"


def _construir_resultado(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    pendiente: float,
    intercepto: float,
    modo_usado: str,
) -> ResultadoRegresion:
    """Consolida todas las metricas de ajuste y diagnostico en una sola estructura."""

    n = len(x_arr)
    suma_x = float(np.sum(x_arr))
    suma_y = float(np.sum(y_arr))
    suma_xy = float(np.sum(x_arr * y_arr))
    suma_x2 = float(np.sum(x_arr**2))
    suma_y2 = float(np.sum(y_arr**2))

    y_pred = pendiente * x_arr + intercepto
    residuos = y_arr - y_pred
    errores_abs = np.abs(residuos)
    y_media = float(np.mean(y_arr))
    x_media = float(np.mean(x_arr))

    # Descomposicion de suma de cuadrados: error, total y explicada.
    ss_res = float(np.sum((residuos) ** 2))
    ss_tot = float(np.sum((y_arr - y_media) ** 2))
    r2 = 1.0 if np.isclose(ss_tot, 0.0) else 1.0 - (ss_res / ss_tot)
    ss_reg = float(np.sum((y_pred - y_media) ** 2))

    # Ajuste numerico para mantener la identidad SST ~= SSR + SSE.
    if ss_reg + ss_res > 0 and not np.isclose(ss_tot, ss_reg + ss_res):
        ss_reg = max(0.0, ss_tot - ss_res)

    # Error estandar de estimacion (requiere grados de libertad n-2).
    if n > 2:
        syx = float(np.sqrt(ss_res / (n - 2)))
    else:
        syx = float("nan")

    gamma = float(r2)
    coef_no_determinacion = max(0.0, 1.0 - gamma)

    sxx = float(np.sum((x_arr - x_media) ** 2))
    # Errores estandar de coeficientes para inferencia (t y F).
    if n > 2 and not np.isclose(sxx, 0.0) and np.isfinite(syx):
        se_a1 = float(syx / np.sqrt(sxx))
        se_a0 = float(syx * np.sqrt((1.0 / n) + (x_media**2 / sxx)))
    else:
        se_a1 = float("nan")
        se_a0 = float("nan")

    t_a1 = float(pendiente / se_a1) if np.isfinite(se_a1) and not np.isclose(se_a1, 0.0) else float("nan")
    t_a0 = float(intercepto / se_a0) if np.isfinite(se_a0) and not np.isclose(se_a0, 0.0) else float("nan")

    if n > 2 and ss_res > 0:
        f_regresion = float((ss_reg / 1.0) / (ss_res / (n - 2)))
    else:
        f_regresion = float("nan")

    cov_xy = float(np.cov(x_arr, y_arr, ddof=0)[0, 1])
    var_x = float(np.var(x_arr))
    var_y = float(np.var(y_arr))
    if np.isclose(var_x, 0.0) or np.isclose(var_y, 0.0):
        corr = 0.0
    else:
        corr = float(np.corrcoef(x_arr, y_arr)[0, 1])

    outliers = _detectar_outliers_mad(residuos)

    return ResultadoRegresion(
        pendiente=float(pendiente),
        intercepto=float(intercepto),
        r2=float(r2),
        x_media=x_media,
        y_media=y_media,
        suma_x=suma_x,
        suma_y=suma_y,
        suma_xy=suma_xy,
        suma_x2=suma_x2,
        suma_y2=suma_y2,
        n=n,
        modo_usado=modo_usado,
        y_estimado=y_pred,
        residuos=residuos,
        mae=float(np.mean(errores_abs)),
        mse=float(np.mean(residuos**2)),
        rmse=float(np.sqrt(np.mean(residuos**2))),
        error_medio=float(np.mean(residuos)),
        correlacion=corr,
        a0=float(intercepto),
        a1=float(pendiente),
        sse=ss_res,
        ssr=ss_reg,
        sst=ss_tot,
        syx=syx,
        gamma=gamma,
        coef_no_determinacion=coef_no_determinacion,
        se_a0=se_a0,
        se_a1=se_a1,
        t_a0=t_a0,
        t_a1=t_a1,
        f_regresion=f_regresion,
        varianza_x=var_x,
        varianza_y=var_y,
        covarianza_xy=cov_xy,
        outliers_detectados=int(np.sum(outliers)),
    )


def generar_tabla_calculo(x: Iterable[float], y: Iterable[float]) -> TablaCalculo:
    """Genera columnas x^2 y x*y para mostrar el procedimiento de calculo."""

    x_arr, y_arr = validar_datos(x, y)
    return TablaCalculo(
        x=x_arr,
        y=y_arr,
        x_cuadrado=x_arr**2,
        xy=x_arr * y_arr,
    )


def calcular_recta_minimos_cuadrados(
    x: Iterable[float],
    y: Iterable[float],
    modo: ModoRegresion = "clasico",
    pesos: Iterable[float] | None = None,
) -> ResultadoRegresion:
    """Calcula m, b y R2 de la recta de minimos cuadrados.

    Implementa las formulas clasicas de regresion lineal simple y
    devuelve tambien sumatorias utiles para explicar el proceso.
    """

    # 1) Validacion de entrada.
    x_arr, y_arr = validar_datos(x, y)

    modo_resuelto = modo
    # 2) Resolucion del modo cuando se elige auto.
    if modo_resuelto == "auto":
        modo_resuelto = _escoger_modo_auto(x_arr, y_arr)

    if modo_resuelto not in {"clasico", "forzar_origen", "ponderado", "robusto_theil_sen"}:
        raise ValueError(
            "Modo invalido. Usa: clasico, forzar_origen, ponderado, robusto_theil_sen o auto."
        )

    # 3) Validacion de pesos solo en modo ponderado.
    w: np.ndarray | None = None
    if modo_resuelto == "ponderado":
        if pesos is None:
            raise ValueError("El modo ponderado requiere un vector de pesos.")
        w = _validar_pesos(pesos, len(x_arr))

    # 4) Ejecucion del algoritmo seleccionado.
    if modo_resuelto == "clasico":
        pendiente, intercepto = _ajuste_clasico(x_arr, y_arr)
    elif modo_resuelto == "forzar_origen":
        pendiente, intercepto = _ajuste_forzar_origen(x_arr, y_arr, w)
    elif modo_resuelto == "ponderado":
        assert w is not None
        pendiente, intercepto = _ajuste_ponderado(x_arr, y_arr, w)
    else:
        pendiente, intercepto = _ajuste_theil_sen(x_arr, y_arr)

    # 5) Construccion de salida enriquecida con todas las metricas.
    return _construir_resultado(
        x_arr=x_arr,
        y_arr=y_arr,
        pendiente=pendiente,
        intercepto=intercepto,
        modo_usado=modo_resuelto,
    )


def predecir(resultado: ResultadoRegresion, x_nuevo: float) -> float:
    """Predice y para un nuevo valor de x usando el modelo entrenado."""

    return float(resultado.pendiente * x_nuevo + resultado.intercepto)


def calcular_residuos(
    x: Iterable[float],
    y: Iterable[float],
    resultado: ResultadoRegresion,
) -> np.ndarray:
    """Calcula residuos como diferencia entre valor real y valor estimado."""

    x_arr, y_arr = validar_datos(x, y)
    y_pred = resultado.pendiente * x_arr + resultado.intercepto
    return y_arr - y_pred
