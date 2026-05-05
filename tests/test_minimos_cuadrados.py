import numpy as np
import pytest
"""Pruebas unitarias de la logica de minimos cuadrados."""

from src.minimos_cuadrados import (
    calcular_recta_minimos_cuadrados,
    calcular_residuos,
    generar_tabla_calculo,
    predecir,
)


def test_recta_ideal():
    """Valida recuperacion exacta de una relacion lineal perfecta."""

    x = [1, 2, 3, 4]
    y = [2, 4, 6, 8]

    resultado = calcular_recta_minimos_cuadrados(x, y)

    assert np.isclose(resultado.pendiente, 2.0)
    assert np.isclose(resultado.intercepto, 0.0)
    assert np.isclose(resultado.r2, 1.0)
    assert resultado.modo_usado == "clasico"
    assert len(resultado.y_estimado) == len(x)


def test_prediccion():
    """Comprueba que la prediccion siga la ecuacion estimada."""

    x = [0, 1, 2]
    y = [1, 3, 5]
    resultado = calcular_recta_minimos_cuadrados(x, y)

    pred = predecir(resultado, 5)

    assert np.isclose(pred, 11.0)


def test_tabla_calculo():
    """Verifica columnas auxiliares x^2 y x*y."""

    tabla = generar_tabla_calculo([1, 2], [3, 4])

    assert np.array_equal(tabla.x_cuadrado, np.array([1, 4]))
    assert np.array_equal(tabla.xy, np.array([3, 8]))


def test_residuos_casi_cero_en_recta_perfecta():
    """En una recta perfecta, los residuos deben ser cercanos a cero."""

    x = [1, 2, 3, 4]
    y = [5, 7, 9, 11]

    resultado = calcular_recta_minimos_cuadrados(x, y)
    residuos = calcular_residuos(x, y, resultado)

    assert np.allclose(residuos, 0.0)


def test_modo_forzar_origen():
    """En forzar_origen, el intercepto debe ser exactamente 0."""

    x = [1, 2, 3, 4]
    y = [2, 4, 6, 8]

    resultado = calcular_recta_minimos_cuadrados(x, y, modo="forzar_origen")

    assert np.isclose(resultado.pendiente, 2.0)
    assert np.isclose(resultado.intercepto, 0.0)


def test_modo_ponderado_requiere_pesos():
    """El modo ponderado sin pesos debe fallar para evitar ambiguedad."""

    with np.testing.assert_raises(ValueError):
        calcular_recta_minimos_cuadrados([1, 2, 3], [1, 2, 3], modo="ponderado")


def test_modo_auto_devuelve_modo_valido():
    """El modo auto debe resolver a uno de los modos implementados."""

    x = [1, 2, 3, 4, 5, 6]
    y = [2.1, 4.0, 5.8, 8.1, 10.2, 12.2]

    resultado = calcular_recta_minimos_cuadrados(x, y, modo="auto")

    assert resultado.modo_usado in {"clasico", "forzar_origen", "robusto_theil_sen"}
    assert resultado.rmse >= 0.0
    assert np.isfinite(resultado.correlacion)


def test_rechaza_nan_en_entradas():
    """El ajuste debe rechazar valores NaN para evitar resultados invalidos."""

    with pytest.raises(ValueError):
        calcular_recta_minimos_cuadrados([1, np.nan, 3], [2, 4, 6])


def test_rechaza_inf_en_entradas():
    """El ajuste debe rechazar valores infinitos."""

    with pytest.raises(ValueError):
        calcular_recta_minimos_cuadrados([1, np.inf, 3], [2, 4, 6])


def test_rechaza_x_constante():
    """No se puede calcular una pendiente si x es constante."""

    with pytest.raises(ValueError):
        calcular_recta_minimos_cuadrados([2, 2, 2], [1, 2, 3])


def test_rechaza_pesos_invalidos():
    """Los pesos negativos o con suma cero deben ser rechazados."""

    with pytest.raises(ValueError):
        calcular_recta_minimos_cuadrados([1, 2, 3], [2, 4, 6], modo="ponderado", pesos=[1, -1, 1])

    with pytest.raises(ValueError):
        calcular_recta_minimos_cuadrados([1, 2, 3], [2, 4, 6], modo="ponderado", pesos=[0, 0, 0])


def test_dataset_grande_lineal():
    """El ajuste clasico debe seguir funcionando en un conjunto grande y lineal."""

    x = np.arange(1, 2001, dtype=float)
    y = 3.0 * x + 7.0

    resultado = calcular_recta_minimos_cuadrados(x, y)

    assert np.isclose(resultado.pendiente, 3.0)
    assert np.isclose(resultado.intercepto, 7.0)
    assert np.isclose(resultado.r2, 1.0)
    assert resultado.n == 2000
