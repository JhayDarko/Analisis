# Guia Completa del Codigo del Proyecto

## 1. Objetivo del proyecto

Este proyecto implementa una aplicacion web en Streamlit para estudiar y aplicar regresion lineal simple con el metodo de minimos cuadrados.

La idea principal es:

- Ingresar datos en pares (x, y).
- Ajustar una recta del tipo y = mx + b.
- Medir la calidad del ajuste con R2.
- Visualizar resultados y residuos.
- Hacer predicciones para nuevos valores de x.

## 2. Estructura y responsabilidad de cada archivo

### app.py

Es la capa de interfaz (UI). Se encarga de:

- Configurar la pagina de Streamlit.
- Recibir datos desde sidebar (manual o CSV).
- Normalizar y limpiar datos.
- Llamar a la logica matematica de src/minimos_cuadrados.py.
- Mostrar tablas, metricas, formulas y graficas.

### src/minimos_cuadrados.py

Es la capa de logica matematica. Aqui esta el nucleo del modelo:

- Validacion de entradas.
- Calculo de pendiente e intercepto.
- Calculo de R2.
- Calculo de residuos.
- Tabla auxiliar (x^2 y x*y).

### tests/test_minimos_cuadrados.py

Pruebas unitarias del modulo matematico. Verifican que:

- La recta ideal se recupere correctamente.
- Las predicciones sean correctas.
- La tabla auxiliar se construya bien.
- Los residuos sean casi cero en un caso perfecto.

### requirements.txt

Define dependencias y versiones fijas:

- streamlit
- numpy
- pandas
- plotly
- pytest

## 3. Flujo completo de ejecucion

1. Se abre la app y se aplica estilo visual.
2. El usuario escoge fuente de datos: Manual o CSV.
3. Se cargan/editar datos en session_state.
4. Se normaliza el DataFrame a columnas x e y numericas.
5. Se calculan:
   - recta de minimos cuadrados,
   - tabla auxiliar,
   - residuos.
6. Se renderizan 6 pestanas:
   - Resumen Ejecutivo
   - Datos
   - Calculo Paso a Paso
   - Visualizacion
   - Prediccion
   - Manual de Usuario
7. Si hay error de datos, se muestra el mismo mensaje en todas las pestanas.

## 4. Detalle de app.py por funciones

## 4.1 _parsear_pares_texto(texto)

Proposito:

- Transformar texto pegado por usuario en formato x,y por linea a DataFrame.

Como funciona:

- Divide por lineas.
- Limpia espacios.
- Ignora lineas vacias.
- Separa por coma y exige exactamente 2 valores.
- Convierte a float.
- Exige al menos 2 pares validos.

Errores comunes capturados:

- Linea sin coma o con mas de 2 valores.
- Menos de 2 pares validos.

## 4.2 _aplicar_estilos()

Proposito:

- Inyectar CSS personalizado para identidad visual.

Como funciona:

- Usa st.markdown con unsafe_allow_html=True.
- Define variables de color, estilos para sidebar, tabs, cards, KPI, alertas y responsividad.

Nota:

- Esta funcion no afecta calculos matematicos.

## 4.3 _mostrar_hero()

Proposito:

- Mostrar cabecera principal de la app (titulo/subtitulo).

## 4.4 _datos_por_defecto()

Proposito:

- Entregar un dataset base para demo y arranque rapido.

## 4.5 _normalizar_dataframe(df)

Proposito:

- Estandarizar cualquier tabla de entrada al esquema esperado por el modelo.

Como funciona:

- Verifica minimo 2 columnas.
- Toma solo las 2 primeras y renombra a x e y.
- Convierte a numerico con coerce.
- Elimina NaN.
- Exige minimo 2 filas validas.

Por que es importante:

- Asegura que el motor matematico reciba datos consistentes.

## 4.6 _mostrar_kpi(resultado)

Proposito:

- Presentar KPI clave del modelo:
  - pendiente (m)
  - intercepto (b)
  - R2

## 4.7 _figura_ajuste(df, pendiente, intercepto)

Proposito:

- Mostrar dispersion de puntos reales y linea ajustada.

Como funciona:

- Calcula y_linea = m*x + b.
- Grafica puntos observados (scatter).
- Grafica linea ajustada (line).

## 4.8 _figura_residuos(df, residuos)

Proposito:

- Visualizar errores del modelo por cada x.

Como funciona:

- Grafica barras de residuos y una linea horizontal y=0.

Interpretacion:

- Si los residuos se distribuyen alrededor de cero sin patron, el ajuste lineal suele ser adecuado.

## 4.9 main()

Proposito:

- Orquestar toda la aplicacion.

Resumen interno:

- Configura pagina.
- Aplica estilo y hero.
- Gestiona entrada de datos en sidebar.
- Crea pestanas.
- Ejecuta pipeline de calculo.
- Renderiza resultados.
- Maneja errores globalmente.

### Flujo en modo Manual

- Permite cargar ejemplo.
- Permite definir cantidad de filas.
- Permite editar tabla directamente con data_editor.
- Permite pegar pares x,y y reemplazar tabla.

### Flujo en modo CSV

- Sube archivo.
- Lee CSV con pandas.
- Normaliza y valida.

## 5. Detalle de src/minimos_cuadrados.py por funciones

## 5.1 Dataclasses

### ResultadoRegresion

Contiene todo el resultado del ajuste:

- pendiente
- intercepto
- r2
- x_media
- y_media
- suma_x
- suma_y
- suma_xy
- suma_x2
- n

Ventaja:

- Facilita transportar resultados y mostrarlos en UI sin variables sueltas.

### TablaCalculo

Guarda columnas auxiliares:

- x
- y
- x_cuadrado
- xy

## 5.2 _to_numpy(data)

Proposito:

- Convertir iterable a numpy array 1D de float.

Validacion:

- Lanza error si no es un vector unidimensional.

## 5.3 validar_datos(x, y)

Reglas aplicadas:

- x e y deben tener misma longitud.
- Deben existir al menos 2 pares.
- x no puede ser constante (varianza ~ 0).
- No se permiten NaN.

Por que existe:

- Evita errores matematicos (division por cero) y resultados invalidos.

## 5.4 generar_tabla_calculo(x, y)

Proposito:

- Construir columnas usadas en el calculo manual:
  - x^2
  - x*y

## 5.5 calcular_recta_minimos_cuadrados(x, y)

Proposito:

- Calcular parametros del modelo lineal y metricas del ajuste.

Pasos internos:

1. Validar datos.
2. Calcular n, sumatorias y denominador.
3. Calcular pendiente m:

m = (n*sum(xy) - sum(x)*sum(y)) / (n*sum(x^2) - (sum(x))^2)

1. Calcular intercepto b:

b = (sum(y) - m*sum(x)) / n

1. Calcular y_pred, SS_res, SS_tot y R2.
1. Retornar ResultadoRegresion.

Caso especial:

- Si SS_tot es 0, se define R2 = 1.0 para evitar division por cero.

## 5.6 predecir(resultado, x_nuevo)

Proposito:

- Evaluar el modelo entrenado para un nuevo x.

Formula:

- y_pred = m*x_nuevo + b

## 5.7 calcular_residuos(x, y, resultado)

Proposito:

- Calcular diferencias entre observado y estimado.

Formula:

- residuo = y_real - y_pred

## 6. Formulas matematicas del proyecto

Recta ajustada:

- y_hat = m*x + b

Pendiente:

- m = (n*sum(xy) - sum(x)*sum(y)) / (n*sum(x^2) - (sum(x))^2)

Intercepto:

- b = y_media - m*x_media

Coeficiente de determinacion:

- R2 = 1 - SS_res / SS_tot

con:

- SS_res = sum((y - y_hat)^2)
- SS_tot = sum((y - y_media)^2)

## 7. Pestañas de la interfaz y como interpretarlas

### Resumen Ejecutivo

- Muestra m, b y R2.
- Muestra la ecuacion final.
- Incluye interpretacion textual.

### Datos

- Muestra el dataset final que realmente se uso para entrenar.

### Calculo Paso a Paso

- Muestra formulas, sumatorias y tabla auxiliar.
- Es la mejor pestaña para defender metodologia en una presentacion.

### Visualizacion

- Grafica de ajuste (puntos + recta).
- Grafica de residuos.

### Prediccion

- Permite ingresar un x nuevo.
- Devuelve y estimada con el modelo actual.

### Manual de Usuario

- Resume instrucciones operativas y buenas practicas.

## 8. Manejo de errores

Errores esperados y su causa:

- Menos de 2 columnas en CSV -> no hay pares x/y suficientes.
- Menos de 2 filas validas -> no se puede ajustar una recta.
- x constante -> pendiente indefinida por denominador cero.
- NaN en datos -> resultados no confiables.
- Formato texto invalido en pegado rapido -> no se puede parsear.

Comportamiento UI:

- El error se replica en todas las pestanas para que el usuario lo vea en cualquier vista.

## 9. Pruebas unitarias explicadas

Archivo:

- tests/test_minimos_cuadrados.py

Casos:

1. test_recta_ideal
   - Verifica que para y=2x se obtenga m=2, b=0 y R2=1.
2. test_prediccion
   - Verifica que predecir produzca el valor correcto en un x nuevo.
3. test_tabla_calculo
   - Verifica x^2 y x*y.
4. test_residuos_casi_cero_en_recta_perfecta
   - Verifica residuos ~ 0 en una relacion perfectamente lineal.

## 10. Preguntas tipicas y respuestas rapidas

### Que representa la pendiente?

Cuanto cambia y cuando x aumenta una unidad.

### Que significa R2?

Proporcion de variabilidad de y explicada por el modelo. Mientras mas cerca de 1, mejor ajuste lineal.

### Por que no se permite x constante?

Porque el denominador de la pendiente queda en cero y la recta no se puede estimar.

### Por que se eliminan NaN?

Porque rompen los calculos numericos y pueden producir resultados invalidos.

### Se puede extrapolar fuera del rango de x?

Se puede calcular, pero es menos confiable. La app recomienda predecir dentro del rango observado.

## 11. Comandos utiles para uso diario

Instalar dependencias:

pip install -r requirements.txt

Ejecutar app:

streamlit run app.py --server.port 8501

Ejecutar pruebas:

pytest -q

Si pytest no detecta src en algunos entornos de Windows:

$env:PYTHONPATH='.'; pytest -q

## 12. Resumen para defensa del proyecto

Si debes explicar el proyecto en poco tiempo, esta es la narrativa recomendada:

1. El problema: modelar relacion lineal entre dos variables.
2. La solucion: minimos cuadrados para estimar y = mx + b.
3. La validacion: controles de calidad de datos + pruebas unitarias.
4. La interpretacion: KPI (m, b, R2), grafica de ajuste y residuos.
5. La aplicacion practica: prediccion para nuevos valores de x.

Con esto puedes responder preguntas tecnicas, metodologicas y operativas del sistema.
