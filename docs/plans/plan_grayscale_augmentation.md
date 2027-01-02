# Plan: un porcentaje de imágenes en gris al entrenar (`grayscale_p`)

**Estado: escrito el 2027-01-02, SIN EJECUTAR.** Orden del usuario ese día: primero entrenar y probar el modelo base (T7 con selector, dataset `demonstrations_sim_v1_xarm5_2027-01-01`); después, y solo cuando él lo diga,
este plan. Nada de lo de aquí está programado ni encendido.

## 1. La pregunta

¿Un modelo que a veces entrena sin color se guía más por la forma de la herramienta, sin perder aciertos con las herramientas de siempre?

**Por qué importa (medido):**

| Modelo, en sus 48 demostraciones reales de validación | En color | En gris | Tono +30° | Tono +120° | Imágenes de otra demostración |
|---|---|---|---|---|---|
| T7 e30 (estado + ayuda 3D): error a 0,75 s, mm | 15,7 | 19,0 | 15,8 | 23,5 | 30,3 |
| T7 e30: va en la dirección correcta, % | 65 | 55 | 65 | 40 | 21 |
| T1 e35 (sin estado, sin ayuda 3D), mm | 16,2 | 19,5 | – | 22,4 | 30,7 |
| T2 e30 (sin estado, con ayuda 3D), mm | 15,7 | 19,6 | – | 26,1 | 30,6 |

- Se guían sobre todo por la forma, pero el color pesa: con los colores cambiados pierden la mitad de lo que les da la imagen. Un giro de tono de 30° no les afecta, porque el entrenamiento ya lo varía ±29°.
- **La ayuda 3D no lo corrige:** T1 y T2 son gemelos salvo por ella, y empeoran casi igual en gris (+3,3 y +3,9 mm); con los colores cambiados, T2 empeora más.
- En el robot real (2026-12-07), el T3 fue a una caja naranja en un intento (34) y en otro no eligió (35); con pinzas azules y amarillas eligió la tijera 3 de 3.
- Límites de la medida: una sola semilla por modelo, y una imagen en gris es algo que nunca habían visto: parte de la pérdida es esa sorpresa.

**El dataset nuevo ya ataca el atajo sin gris:** en 700 demostraciones hay tres herramientas rojas o naranjas en la mesa a la vez, así que «ir a lo naranja» falla. Por eso la respuesta puede ser «no hace falta».

## 2. Qué dice la literatura (cotejar con la versión publicada antes de citar)

- **En contra del gris solo:** RAD (Laskin et al., NeurIPS 2020), tabla 2: en 6 pruebas de juegos ProcGen, el gris no mejoró claramente ninguna y empeoró 3 (BigFish 1,5 contra 1,9 y 2,1 contra 4,3; StarPilot 10,6 contra 18,0).
  Lo que más ayudó fue el recorte al azar, que nuestro entrenamiento ya usa (224 de 256).
- **A favor de variar lo fotométrico en robots:** Xie et al. (ICRA 2024) separan qué dificulta generalizar: la distorsión de brillo, saturación, tono y contraste ayuda con las texturas; el recorte, con la cámara, los
  distractores y la mesa. No prueban el gris.
- **Cuánto:** SimCLR (ICML 2020) usa gris en el 20 % de las imágenes, en aprendizaje sin etiquetas.

## 3. Qué se cambia

**Una sola cosa:** `--grayscale_p 0.15` en `train.py`. Cada muestra, al entrar a la red, pasa a gris con probabilidad 0,15 (los dos cuadros de una muestra, juntos). Todo lo demás, igual que el modelo base: dataset, partición,
selector, ayuda 3D (la profundidad no depende del color), semilla y épocas.

**Por qué no duplicar el dataset en gris:** serían las mismas trayectorias y escenas, con 80 a 100 GB más y el doble de pasos por época. Al vuelo, cada época ve otras imágenes en gris y no ocupa disco. Además, la mitad en gris
quita demasiado: el color es información útil para distinguir las herramientas reales, que no cambian de color.

| Modelo | `grayscale_p` | Cuándo |
|---|---|---|
| M0, base | 0 | entrenándose desde el 2027-01-02 |
| M1 | 0,15 | al ejecutar este plan |
| M2, opcional | 0,30 | solo si M1 mejora con colores cambiados y no pierde en color |

## 4. Cómo se mide (fijado antes de ver resultados)

Las mismas 200 escenas para los dos modelos, por pares: `experiments/celda_xarm5/evaluation_v11/all_tools.json` (las cinco en la mesa, ir a la indicada) y `one_tool.json`. Acierto: el del evaluador (herramienta correcta, sujeta
y término declarado).

| Prueba | Qué ve el modelo | Para qué |
|---|---|---|
| A. Normal | la imagen tal cual | que el gris no haga perder aciertos |
| B. Colores cambiados | la imagen con el tono girado 120° antes de dársela | si se guía por la forma |
| C. Gris | la imagen en gris | lo mismo, sin colores engañosos |

B y C se hacen en el programa que sirve el modelo (`politica_servidor.py --image_colour hue120|gray`): **el mundo no se toca**. Una caja naranja de verdad en la mesa sería la prueba más parecida a la del robot, pero cambia el
mundo: necesita autorización aparte.

- **Estadística:** McNemar exacto por pares en cada prueba, con Holm sobre B y C; diferencia con intervalo de Newcombe al 95 %.
- **Se adopta M1** si en A el límite inferior del intervalo de la diferencia no baja de −5 puntos **y** en B o C mejora de forma significativa. Si mejora B o C pero pierde en A, se informa el compromiso y el robot sigue con M0.
  Si no mejora nada, se descarta.
- **Además, sin decidir con ello:** la tabla de la sección 1 con las 198 de validación; obediencia al selector (`choice_other`) en color y en gris; y a cuál herramienta fue cuando se equivocó, mirando sobre todo la pareja tijera
  roja y tijera naranja, que es donde quitar el color puede hacer daño.
- La época se elige con las mismas reglas que en M0. El segundo juego (`evaluation_v11_b`) solo se usa una vez, con la época elegida de cada modelo.

## 5. Pasos, cuando el usuario lo autorice

1. `visuomotor_core/training/augment.py`: `grayscale_p`, después de la variación de color y con los mismos pesos de luminancia. Opción en `train.py`, guardada en `training_meta.json` y comprobada al reanudar.
2. Pruebas: con 0 da exactamente lo mismo que hoy; la fracción en gris es la pedida; los dos cuadros de una muestra coinciden; una imagen en gris tiene los tres canales iguales.
3. `politica_servidor.py --image_colour none|gray|hue120`, y su paso por `evaluar.sh`.
4. Medir B y C **primero con M0**: si ya acierta casi igual con los colores cambiados, no hace falta entrenar M1 y el plan termina ahí.
5. Entrenar M1 en la PC de escritorio, con el mismo comando que M0 más `--grayscale_p 0.15`.
6. Evaluar, decidir con la regla de arriba y registrar en `experiments/celda_xarm5/`.

## 6. Lo que no se hace

- Ni duplicar el dataset, ni grabar de nuevo, ni tocar el mundo.
- Ni cambiar otra cosa a la vez: si además se quiere un giro de tono mayor o el selector solo en las acciones, son otros experimentos.
- Ni elegir el porcentaje mirando las pruebas finales.
