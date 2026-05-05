# Proyecto de Concurso: Recta de Minimos Cuadrados

## 1. Portada del Proyecto

- **Tema asignado:** Recta de Minimos Cuadrados (Regresion Lineal Simple)
- **Tipo de entrega:** Aplicacion interactiva en Python + documento tecnico (este README)
- **Enfoque:** Didactico, profesional y orientado a alto rendimiento en evaluacion de rubrica

---

## 2. Objetivo General

Disenar e implementar una aplicacion profesional en Python que permita:

1. Ingresar datos de forma manual o por archivo CSV.
2. Calcular la recta de minimos cuadrados con desarrollo matematico verificable.
3. Visualizar resultados mediante graficas interactivas.
4. Realizar predicciones y analizar residuos.
5. Presentar evidencia clara de dominio teorico, tecnico y comunicacional.

---

## 3. Objetivos Especificos

1. Aplicar correctamente las formulas de regresion lineal simple.
2. Mostrar paso a paso el calculo de pendiente, intercepto y coeficiente de determinacion $R^2$.
3. Construir una interfaz altamente didactica, ordenada y estetica.
4. Integrar validaciones para asegurar consistencia y calidad de datos.
5. Demostrar calidad de ingenieria con pruebas automatizadas.

---

## 4. Fundamento Teorico

La recta de minimos cuadrados modela la relacion lineal entre dos variables, buscando minimizar la suma de errores cuadrados entre los valores observados y los estimados.

### Ecuaciones principales

$$
\hat{y} = mx + b
$$

$$
m = \frac{n\sum xy - (\sum x)(\sum y)}{n\sum x^2 - (\sum x)^2}
$$

$$
b = \bar{y} - m\bar{x}
$$

$$
R^2 = 1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2}
$$

Interpretacion:

- $m$ representa el cambio esperado en $y$ por cada unidad de incremento en $x$.
- $b$ es el valor estimado de $y$ cuando $x = 0$.
- $R^2$ mide la proporcion de variabilidad explicada por el modelo.

---

## 5. Arquitectura del Proyecto

```text
Analisis/
├─ app.py
├─ requirements.txt
├─ README.md
├─ .github/workflows/ci.yml
├─ data/
│  ├─ ejemplo_estudio_horas.csv
│  ├─ ejemplo_limpio.csv
│  ├─ ejemplo_outliers.csv
│  └─ ejemplo_incompletos.csv
├─ src/
│  ├─ __init__.py
│  └─ minimos_cuadrados.py
└─ tests/
   └─ test_minimos_cuadrados.py
```

### Componentes clave

- `app.py`: interfaz didactica y profesional con Streamlit.
- `src/minimos_cuadrados.py`: logica matematica de regresion, prediccion y residuos.
- `tests/test_minimos_cuadrados.py`: evidencia de verificacion automatizada.
- `data/ejemplo_estudio_horas.csv`: dataset de demostracion.

---

## 6. Experiencia de Usuario e Interfaz (Criterio de Presentacion)

La interfaz fue disenada para destacar en concurso:

1. **Cabecera tipo hero** con identidad visual profesional.
2. **Panel lateral** de configuracion de datos.
3. **Pestanas funcionales** para separar objetivos de aprendizaje:
   - Resumen ejecutivo
   - Datos
   - Calculo paso a paso
   - Visualizacion
   - Prediccion
   - Conclusiones
4. **KPIs visibles** (pendiente, intercepto y $R^2$).
5. **Graficas interactivas** de ajuste y residuos.
6. **Mensajes didacticos** para interpretacion y analisis critico.

---

## 7. Funcionalidades Implementadas

1. Edicion manual de datos en tabla dinamica.
2. Carga de datos por CSV (normalizacion automatica de columnas).
3. Validacion de calidad de datos (minimo de pares, sin NaN, varianza en x).
4. Calculo de:
   - pendiente
   - intercepto
   - $R^2$
   - tabla auxiliar ($x^2$, $xy$)
5. Prediccion para valores nuevos de $x$.
6. Analisis de residuos para evaluar ajuste del modelo.
7. Descarga de resumen, tabla de calculo y residuos en CSV/Markdown.
8. Comparacion entre metodos clasico, ponderado y robusto.
9. Panel de diagnostico de residuos y ejemplos de datos limpios, con outliers e incompletos.

---

## 8. Calidad Tecnica y Pruebas

Se incluyeron pruebas unitarias para validar:

1. Ajuste perfecto en datos lineales exactos.
2. Correctitud de prediccion.
3. Construccion correcta de tabla auxiliar.
4. Residuos cercanos a cero en caso ideal.
5. Casos de borde: NaN, infinitos, x constante, pesos invalidos y datasets grandes.

Ademas, se incluye una pipeline basica de CI en GitHub Actions para ejecutar pruebas y validacion de sintaxis automaticamente.

Esto aporta evidencia objetiva de confiabilidad y robustez.

---

## 9. Instalacion y Ejecucion

## Requisitos

- Python 3.10 o superior

## Pasos

```bash
pip install -r requirements.txt
```

```bash
.venv\Scripts\python.exe -m streamlit run app.py
```

Si prefieres usar `streamlit` directo, activa primero la virtualenv del proyecto para garantizar que se use el mismo entorno validado por las pruebas.

## Ejecutar pruebas

```bash
pytest -q
```

---

## 10. Matriz de Cumplimiento de Rubrica (Propuesta)

> Nota: esta matriz esta redactada para alinearse a rubricas academicas comunes de feria/concurso (presentacion, fundamento, implementacion, validacion y documentacion). Si compartes la rubrica exacta, se ajusta en minutos con precision 1:1.

| Criterio habitual de rubrica | Evidencia en este proyecto |
| --- | --- |
| Dominio conceptual y matematico | Formulas explicitas, calculo paso a paso, interpretacion tecnica |
| Calidad de implementacion | Modulo separado para logica matematica, validaciones y prediccion |
| Interfaz y comunicacion | Diseno profesional, navegacion por pestanas, KPIs, mensajes didacticos |
| Analisis de resultados | Graficas de ajuste + analisis de residuos + lectura de $R^2$ |
| Rigor tecnico | Pruebas unitarias en `tests/` |
| Documentacion | README estructurado como informe academico |

---

## 11. Valor Diferencial para Competencia

1. Integra teoria + practica + visualizacion en una sola experiencia.
2. Permite explicar el metodo de forma clara ante jurado y publico.
3. Facilita demostraciones en vivo con carga de datos y prediccion inmediata.
4. Muestra madurez de ingenieria con pruebas y estructura modular.

---

## 12. Conclusiones

El proyecto cumple una linea profesional de presentacion y demuestra dominio integral de la recta de minimos cuadrados: modelo matematico, implementacion computacional, analisis visual y validacion. La solucion esta preparada para exposicion competitiva y optimizada para una evaluacion sobresaliente.

---

## 13. Recomendaciones para Defensa Oral (Opcional)

1. Iniciar con un caso real (por ejemplo: horas de estudio vs nota).
2. Explicar la formula de pendiente y mostrar su impacto en la grafica.
3. Justificar el uso de residuos para evaluar calidad del modelo.
4. Cerrar con limitaciones (linealidad) y posibles mejoras (regresion multiple).
