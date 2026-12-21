# Guion de la presentación grabada (10 minutos)

Los párrafos se dicen; las líneas que empiezan con «>» son indicaciones de grabación y no se leen.
Entre paréntesis va el inicio acumulado de cada diapositiva, a 140 palabras por minuto. El texto tiene unas 1330
palabras, es decir, 9 min 30 s de voz. Con las pausas al cambiar de diapositiva y al señalar las figuras, la grabación
queda cerca de 10 minutos (el rango pedido es de 9 a 11).

## 1. Título (0:00)

Buenas tardes. Presento un trabajo de Ciencia de Datos sobre una pregunta concreta. Una política que controla un brazo robótico, entrenada imitando a un experto, ¿mejora cuando se la ajusta con aprendizaje por refuerzo? La tarea es tomar una tijera de poda en simulación. Voy a contar la pregunta, cómo se midió y qué se encontró, incluido lo que no se pudo concluir.

## 2. El problema y la pregunta (0:27)

Una Diffusion Policy es una red que, a partir de la imagen de una cámara y de la posición del brazo, genera un bloque de movimientos futuros. Se entrena por imitación. Aquí copió seiscientas sesenta y siete demostraciones de un experto programado.

El problema de la imitación es que la política no tiene cómo corregirse. Si un pequeño error la lleva a una situación que las demostraciones no mostraban, no sabe qué hacer. DPPO es un método de aprendizaje por refuerzo hecho para este tipo de política. La ajusta con la recompensa que entrega el entorno, sin cambiar su arquitectura.

La pregunta es si la tasa de éxito cambia al ajustarla con DPPO. Y la planteo en dos zonas, dentro de la región de la mesa que cubrían las demostraciones y fuera de ella. La variable principal es el éxito; la precisión de aproximación es un resultado secundario.

> Señalar el diagrama al decir «política base» y «política ajustada».

## 3. La tarea (1:30)

Así se ve la tarea. El brazo, un xArm Lite 6 simulado en Isaac Sim, parte siempre de la misma posición, que llamo HOME, y ve la mesa con una cámara en la muñeca. Tiene que tomar la tijera, subirla al menos ocho centímetros y volver a HOME. La recompensa es dispersa. Vale uno si lo logra todo y cero si no, sin premios intermedios.

> Señalar las tres imágenes en orden.

## 4. Cómo se ajusta con DPPO (1:58)

El ajuste es un ciclo. La política actúa en tres simulaciones en paralelo, y cada intento deja su recompensa en un búfer, cuatro mil quinientas transiciones por iteración. Con ellas, PPO actualiza la red y limita cuánto puede cambiar en cada paso, para que el aprendizaje sea estable. Solo se ajusta la U-Net, la parte que genera los movimientos. El codificador que interpreta la imagen queda congelado.

> Recorrer el diagrama en el sentido de las flechas.

## 5. Antes de medir, corregir el entorno (2:27)

Antes de comparar había un problema. El informe de avance comparó los dos modelos en diez episodios, y ambos lograron ocho de diez, sin ninguna pose donde uno ganara y el otro no. Con eso no se podía concluir nada.

Al revisar el entorno de simulación encontré siete diferencias con el lazo de control con que se grabaron las demostraciones: el período de control, la cámara, un suavizador de la pose, el signo del cuaternión, las ganancias del controlador, el reinicio de las articulaciones y el umbral de cierre de la pinza. Las corregí y lo verifiqué de dos formas. Al reproducir ocho demostraciones, las ocho toman el objeto. Y en treinta poses de validación, la política base pasó de dos a ocho éxitos. Seis poses mejoran y ninguna empeora.

> Señalar el 2 y el 8.

## 6. Diseño de la evaluación (3:22)

Para evaluar fijé trescientas poses iniciales de la tijera antes de entrenar, cien por nivel. En la figura, la zona azul es la que cubrían las demostraciones, y ahí están las poses ID. Las naranjas, OOD-cerca, quedan fuera de esa zona pero dentro de lo que alcanzan las acciones de la base, el rectángulo punteado. Las moradas, OOD-lejos, quedan fuera de ambos.

La comparación es pareada. Los dos modelos parten de la misma pose con el mismo ruido, así que las diferencias se deben al modelo. La prueba es la de McNemar exacta, sobre las poses donde un modelo tuvo éxito y el otro no, con corrección de Holm por los tres niveles. Y se evalúa la última iteración del entrenamiento. No elegí ningún punto de control mirando estas poses.

> Señalar la zona azul, el rectángulo punteado y los tres grupos de puntos.

## 7. Entrenamiento (4:18)

El entrenamiento duró casi veintitrés horas, con doscientas treinta y tres iteraciones y cuatrocientos treinta y un episodios. Fue una sola corrida, y vuelvo sobre eso en los límites.

La figura muestra la tasa de éxito de los episodios de entrenamiento en el nivel ID, en cinco bloques sucesivos. Sube de catorce de cuarenta y nueve en el primero a veintidós de cuarenta y nueve en el último, pero los intervalos se solapan. Además, estos episodios usan ruido de exploración, así que la cifra solo describe el entrenamiento. La comparación formal es la evaluación en las poses de prueba.

> Señalar la primera y la última barra.

## 8. Resultado principal (5:00)

Este es el resultado principal. Dentro de la zona de las demostraciones, la base completó treinta de cien poses y DPPO cuarenta y seis. De las veintiocho poses donde difieren, en veintidós ganó DPPO y en seis la base. Son dieciséis puntos de diferencia, con un intervalo de confianza de seis a veinticinco y medio, y un valor p de cero coma cero once después de Holm.

Fuera de la zona no hay evidencia de cambio. Cerca del borde, cada modelo logró dos poses de cien, y lejos, ninguna. Con recompensa dispersa, si la política casi nunca tiene éxito en una zona, no hay señal que reforzar. En el entrenamiento hubo solo tres éxitos en ciento cuarenta y cinco episodios fuera de la zona.

> Señalar primero el 30 y el 46, luego las barras bajas.

## 9. Precisión de aproximación (5:54)

El informe de avance preguntaba también por la precisión. Aquí la mido con la distancia mínima que alcanza la pinza al objeto en cada episodio de las poses ID. La curva naranja, DPPO, está a la izquierda de la azul, es decir, más cerca del objeto. La mediana baja de veintisiete coma nueve a quince milímetros, y los episodios que llegan a menos de tres centímetros pasan de cincuenta y cuatro a setenta y tres.

Pero cuando los dos modelos completan la tarea, el contacto es el mismo, cuatro coma uno frente a cuatro coma seis milímetros. DPPO lleva la pinza al objeto en más poses, pero no agarra con más finura. Es un resultado secundario y descriptivo.

> Señalar la línea punteada de tres centímetros.

## 10. La escena cambió (6:44)

Hay un problema que cambia la lectura del resultado. Después de grabar las demostraciones, la escena de simulación cambió. Las imágenes muestran lo que ve la cámara al inicio. A la izquierda, en las demostraciones. Al centro, en la escena actual, con otro fondo y otra luz. A la derecha, en una reconstrucción de la disposición original.

Evalué ambos modelos en treinta poses de validación, en las dos escenas. La base completa nueve en la escena actual y veinticinco en la reconstruida, así que el cambio de escena explica la mayor parte de sus fracasos. Y en la escena reconstruida, DPPO no la mejora, con veintitrés frente a veinticinco. Con treinta poses no se puede probar la diferencia entre modelos, pero el patrón sugiere que parte de la ganancia de DPPO es adaptarse a la escena en que entrenó.

> Señalar las tres imágenes de izquierda a derecha, luego la fila de la escena reconstruida.

## 11. Alcance del resultado (7:44)

Resumo el alcance con el mismo criterio del informe. Se puede afirmar que, dentro de la zona de las demostraciones y en la escena de entrenamiento, el éxito subió de treinta a cuarenta y seis por ciento, que la aproximación mejoró y que fuera de la zona no hay evidencia de cambio.

Hay cuatro límites. Fue una sola corrida, así que no conozco la variación entre semillas. No se pudo separar cuánto es aprender la tarea y cuánto adaptarse a la escena. Los pesos de las regiones de entrenamiento se fijaron mirando fracasos de la base en poses de prueba, y eso pudo favorecer la ganancia en ID. Y el éxito se estima sin sensor de fuerza.

Quedó fuera el robot real, otras herramientas y escenas, el error de seguimiento y el terminal, que en poses nuevas no tienen una trayectoria de referencia, y un presupuesto mayor que cuatrocientos treinta y un episodios.

> Esta diapositiva se dice despacio: es el criterio de límites del trabajo.

## 12. Conclusión y siguiente paso (8:49)

En conclusión, DPPO subió la tasa de éxito de treinta a cuarenta y seis por ciento dentro de la zona de las demostraciones, en la escena donde se ajustó, y fuera de ella no hay evidencia de cambio. Parte de esa ganancia puede ser adaptación a la escena.

El siguiente paso es ajustar en la escena reconstruida o con variaciones de luz y fondo, y repetir con varias semillas. El código y los datos de la evaluación están en el repositorio, y un solo comando regenera las cifras que mostré. Muchas gracias.

---

## Preguntas probables

1. **¿Por qué no hay mejora fuera de la zona?** Con recompensa dispersa, PPO solo refuerza lo que la política ya logra de vez en cuando. En OOD hubo 3 éxitos en 145 episodios de entrenamiento, así que no hubo señal.
2. **¿Es una mejora real o solo adaptación a la escena?** No se pudo separar. En la escena reconstruida DPPO no superó a la base (23 de 29 frente a 25 de 30), y con 30 poses no es concluyente.
3. **¿Por qué una sola semilla?** Una corrida tomó 22,7 horas y con el plazo no alcanzó otra. El resultado describe esta corrida, no el método en general.
4. **¿Se usaron las poses de prueba para ajustar algo?** No se eligió ningún punto de control con ellas: se evaluó la última iteración, fijada de antemano. La única excepción son los pesos de las regiones de entrenamiento, fijados mirando fracasos de la base en prueba (nunca resultados de DPPO). Eso concentró el entrenamiento en ID y pudo favorecer la ganancia ahí; está declarado como límite.
5. **¿Qué pasó con la simulación que perdió la física?** Los 29 episodios afectados se repitieron todos, sin mirar su resultado, y el análisis sin repetirlos da la misma conclusión.
