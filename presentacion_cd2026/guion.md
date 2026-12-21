# Guion de la presentación grabada (10 minutos)

Convención: los párrafos son lo que se dice; las líneas que empiezan con «>» son indicaciones de edición y no se leen.
Los tiempos entre paréntesis son el inicio acumulado de cada diapositiva a 140 palabras por minuto; el total es de unas 1350 palabras, cerca de 9 minutos 45 segundos (el rango pedido es de 9 a 11).

## 1. Título (0:00)

Buenas tardes. Voy a presentar un trabajo de Ciencia de Datos sobre una pregunta concreta: si una política de control de un brazo robótico, entrenada imitando a un experto, mejora cuando se le permite aprender de su propia experiencia. La tarea es tomar una tijera de poda, en simulación. Voy a contar la pregunta, cómo se midió y qué se encontró, incluyendo lo que no se pudo concluir.

> Mostrar la portada 20 segundos.

## 2. El problema y la pregunta (0:29)

Una Diffusion Policy es una red que, a partir de la imagen de una cámara y de la posición del brazo, genera un bloque de movimientos futuros. Se entrena por imitación: copia lo que hacía un experto en las demostraciones. Aquí fueron seiscientas sesenta y siete demostraciones hechas por un experto programado.

El problema de la imitación pura es que la política no tiene cómo corregirse. Si un pequeño error la lleva a una situación que las demostraciones no mostraban, no sabe qué hacer. Una forma de corregirlo es el aprendizaje por refuerzo: el robot intenta la tarea y recibe una recompensa. DPPO es un método que aplica ese aprendizaje directamente a la Diffusion Policy, sin cambiar su arquitectura.

La pregunta es esta: cuando se ajusta la política con DPPO, ¿cambia su tasa de éxito? Y la pregunto en dos zonas: dentro de la región de la mesa donde estaban las demostraciones, y fuera de ella.

> Señalar el diagrama de tres cajas al decir «política base» y «política ajustada».

## 3. La tarea y cómo se ajusta (1:36)

La tarea es tomar la tijera de poda, subirla al menos ocho centímetros y volver a la posición de inicio. La recompensa es dispersa: uno si lo logra y cero si no. No hay premios intermedios.

El ajuste funciona como se ve en el diagrama. La política genera acciones, la simulación las ejecuta en tres instancias de Isaac Sim en paralelo, y cada intento deja una recompensa que se guarda en un búfer de cuatro mil quinientas muestras. Con ellas se actualiza la política con PPO, un método que limita cuánto puede cambiar la red en cada paso para que el aprendizaje sea estable. Solo se ajusta la red que genera los movimientos; la parte que interpreta la imagen queda congelada.

> Recorrer el diagrama en el sentido de las flechas: actor, simulación, búfer, actualización.

## 4. Antes de medir: corregir el entorno (2:28)

Antes de comparar había un problema previo. El informe de avance del curso comparó los dos modelos en diez episodios, con ocho éxitos de diez en cada uno. Sin ninguna diferencia, esa muestra no permitía concluir nada.

Al revisar el entorno de simulación encontré siete diferencias con el lazo de control con que se grabaron las demostraciones: el período de control, la resolución de la cámara, un suavizador de la pose, el signo del cuaternión, las ganancias del controlador, el reinicio de las articulaciones y el umbral de cierre de la pinza.

Las corregí y verifiqué que funcionaba: reproduciendo ocho demostraciones, la pinza toma el objeto a menos de dos milímetros y medio, y lo sube más de veinte centímetros. Con treinta poses, la política base completó seis más con el entorno corregido y ninguna menos. Esa corrección es parte del resultado.

## 5. Diseño de la evaluación (3:30)

Para evaluar fijé trescientas poses iniciales de la tijera antes de entrenar, en tres niveles que muestra la figura. En azul están las poses dentro de la zona de las demostraciones, que llamo ID. En naranja y en morado, las que quedan fuera: cerca del borde y lejos de él. Cada nivel tiene cien poses.

La comparación es pareada: cada modelo parte de la misma pose con el mismo ruido inicial, de modo que las diferencias se deben al modelo. La prueba principal es la de McNemar exacta sobre las poses donde un modelo tuvo éxito y el otro no, con corrección de Holm porque son tres niveles. Y se evalúa la última iteración del entrenamiento: no elegí ningún punto de control mirando las poses de prueba.

> Al comentar la figura: señalar la zona azul y el borde con las poses naranjas.

## 6. Entrenamiento (4:25)

El entrenamiento duró casi veintitrés horas: doscientas treinta y tres iteraciones y cuatrocientos treinta y un episodios. Fue una sola corrida, y eso es una limitación que vuelvo a mencionar.

La figura muestra la tasa de éxito durante el entrenamiento, dentro de la zona de las demostraciones, dividida en cinco tramos. Sube de un veintiséis a un cuarenta y uno por ciento, con altibajos. Esta cifra se midió con ruido de exploración, así que la uso solo como descripción: la comparación formal es la evaluación en las trescientas poses de prueba.

> Al comentar la figura: la primera barra es 15 de 58 y la última 24 de 59.

## 7. Resultado principal (5:05)

Este es el resultado principal. Dentro de la zona de las demostraciones, la política base completó treinta de cien poses, y la ajustada con DPPO, cuarenta y seis. Son dieciséis puntos de diferencia, con un intervalo de confianza de seis a veinticinco puntos. De las veintiocho poses donde los modelos difieren, en veintidós ganó DPPO y en seis la base. La prueba de McNemar con Holm da un valor p de cero coma cero once.

Fuera de la zona, no hay evidencia de cambio. Cerca del borde, cada modelo logró dos poses de cien. Lejos del borde, ninguno logró ninguna. Con recompensa dispersa, si la política casi nunca tiene éxito en una zona, no hay señal que reforzar: durante el entrenamiento hubo solo tres éxitos en ciento cuarenta y cinco episodios allí.

> Al comentar las barras: señalar primero el 30 y el 46, luego las barras bajas.

## 8. Resultado secundario: precisión (6:00)

El informe de avance preguntaba también por la precisión. Aquí la mido con la distancia mínima que alcanza la pinza al objeto en cada episodio. La figura muestra la distribución acumulada en la zona ID: la curva naranja, DPPO, está a la izquierda de la azul, es decir, más cerca del objeto. La mediana baja de veintisiete coma nueve a quince milímetros, y los episodios que llegan a menos de tres centímetros pasan de cincuenta y cuatro a setenta y tres.

Pero hay que leerlo bien. Cuando los dos modelos completan la tarea, el contacto es el mismo: cuatro coma uno frente a cuatro coma seis milímetros. DPPO lleva la pinza al objeto en más poses; no agarra con más finura. Y este análisis es descriptivo: no estaba previsto como contraste.

> Al comentar la figura: señalar la línea punteada de tres centímetros.

## 9. Un confusor: la escena cambió (6:56)

Hay un problema que puede cambiar la lectura del resultado. Después de grabar las demostraciones, la escena de simulación cambió: se movieron el robot y la mesa, y cambiaron el fondo y la luz. Para separar el efecto de la escena del efecto del modelo, reconstruí la disposición original y evalué ambos modelos en treinta poses de validación, en las dos escenas.

La tabla muestra lo que pasó. La política base completa nueve poses en la escena actual y veinticinco en la reconstruida: el cambio de escena explica la mayor parte de sus fracasos. Y en la escena reconstruida, DPPO no mejora a la base: veintitrés frente a veinticinco. Con treinta poses no puedo probar la diferencia entre modelos, pero el patrón sugiere que parte de la ganancia de DPPO es adaptarse a la escena en que entrenó, y no ejecutar mejor la tarea.

## 10. Alcance: qué se obtuvo y qué quedó fuera (7:59)

Resumo el alcance. Se puede afirmar que, dentro de la zona de las demostraciones y en la escena de entrenamiento, el éxito subió de treinta a cuarenta y seis por ciento, que la aproximación mejoró, y que fuera de la zona no hay evidencia de cambio.

No se pudo medir cuánto de la mejora es la tarea y cuánto es adaptación a la escena; tampoco la variación entre semillas, porque fue una sola corrida; ni el error de seguimiento y el error terminal que reportaba el informe de avance, porque para poses nuevas no existe una trayectoria de referencia.

Y quedó fuera: el robot real, otras herramientas u otras escenas, y un presupuesto mayor: usé cuatrocientos treinta y un episodios, poco frente a los ajustes con decenas o cientos de entornos en paralelo que reporta la literatura. Todo el resultado supone además que el éxito se estima sin sensor de fuerza.

> Esta diapositiva se lee despacio: es el criterio de límites del trabajo.

## 11. Conclusión y siguiente paso (9:03)

En conclusión: DPPO subió la tasa de éxito de treinta a cuarenta y seis por ciento dentro de la zona de las demostraciones, en la escena donde se ajustó, y no hay evidencia de cambio fuera de ella. Esa ganancia puede ser en parte adaptación a la escena.

El siguiente paso es ajustar en la escena reconstruida o con variaciones de luz y fondo, y repetir con varias semillas. Todo el código y los datos de evaluación están en el repositorio, y un solo comando regenera las cifras principales que mostré. Muchas gracias.

---

## Preguntas probables

1. **¿Por qué no hay mejora fuera de la zona?** Con recompensa dispersa, PPO solo refuerza lo que la política ya logra de vez en cuando. En OOD hubo 3 éxitos en 145 episodios de entrenamiento: no hubo señal.
2. **¿Es una mejora real o solo adaptación a la escena?** No se pudo separar. En la escena reconstruida DPPO no superó a la base (23 de 29 frente a 25 de 30), y con 30 poses no es concluyente.
3. **¿Por qué una sola semilla?** Una corrida tomó 22,7 horas; con el plazo no alcanzó otra. El resultado describe esta corrida, no el método en general.
4. **¿Se eligió el mejor punto de control con las poses de prueba?** No: se evaluó la última iteración, fijada de antemano.
5. **¿Qué pasó con la simulación que perdió la física?** Los 29 episodios afectados se repitieron todos, sin mirar su resultado; el análisis sin repetirlos da la misma conclusión.
