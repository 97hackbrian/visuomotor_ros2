# Plan: ambiente exterior y variación de la celda simulada (2026-12-30)

**Pedido del usuario:** el fondo de aire libre del mundo anterior y, al grabar demostraciones, cambios de iluminación, oclusiones, viento
y un poco de polvo. Lo principal es la **iluminación**: el mundo anterior tenía una sola luz fija que hacía de sol.

**Estado (2026-12-30): hecho A1–A7 en la portátil**, más el modo `mesa_real` (§0). Prueba completa con el robot (`check_ros_flow.py`): 8/8 en `mesa_real` y en
`exterior`, con la mesa baja y con la elevada (0,24–0,26 mm). A veces el gripper cerraba sin sujetar, por dos causas ya corregidas:

1. **El puente:** al armar con algo agarrado creía que la garra estaba abierta e ignoraba la orden de abrir (`xarm5_bridge.py`). **También le habría
   pasado al robot real.**
2. **La prueba:** cambiaba la escena con el brazo abajo y la herramienta caía sobre el gripper (24 mm fuera de lugar). Hay que pedir el ambiente
   con el brazo en HOME3.

**Decisiones del usuario (2026-12-30):**

- Cielos nuevos: sí. Son 4 de Poly Haven (CC0): mediodía, campo con nubes, mañana y nublado.
- **La cámara no se mueve.** En cambio, **la mesa se corre hasta 7 cm**, una vez por demostración. Hacia el robot casi no puede (0,5 cm):
  tocaría la caja del frente de la base.
- Mantel variable: sí.
- **La mitad de las demostraciones, lo más fieles posible a la mesa real** (posición y luz), con el suelo verde. Reemplaza el 25 % de
  laboratorio que se había propuesto.
- **Los ArUco se tapan al azar en cada demostración** (libre, a medias o del todo), también con luz de laboratorio.
- El fondo debe coincidir con la luz de la escena. Se saca de cada cielo la dirección, el color y la fuerza de su sol
  (`prepare_sky.py`) y con eso se alumbra: por eso ya no sale un fondo oscuro con la mesa a pleno sol.
- No grabar demostraciones hasta tener las herramientas escaneadas.

**Desde el 2026-12-31, qué porcentaje sale de cada cosa se elige en una receta** (pedido del usuario): `tools/sim/celda_xarm5/demo_recipe.yaml`, con porcentajes que se cumplen exactos. Reemplaza los
niveles 0 a 3 y las probabilidades de este plan. Qué significa cada opción está en `environment_params.yaml`, y todos los nombres quedaron en inglés: `mesa_real` es ahora `real_table`; `exterior`,
`outdoor`. Uso: `/sim/environment/command` con `{"seed": 12, "scene": "auto"}` (`tools/sim/celda_xarm5/README.md`, «La receta»).

## 0. Modo `mesa_real` (la mitad de las demostraciones)

Se midió en las grabaciones reales en vez de ajustarlo a ojo: 302 primeros cuadros (v8 y v9) y 29 demostraciones de Free-Drive, donde la
pose de la cámara sale de los encoders. Programas en `tools/sim/celda_xarm5/real/`; números en
`experiments/celda_xarm5/2026-12-30_mesa_real/README.md`.

- **Posición:** la mesa está girada −1,35° respecto de los ArUco y centrada en y = −0,020 m. Entre demostraciones se mueve ~1 cm y medio grado:
  eso es lo que varía en este modo, no los 7 cm.
- **Altura:** cada demostración puede subir la mesa (`elevacion`, hasta 12 cm). Con 10,4 cm queda donde estuvo la mesa elevada de v9 y Free-Drive.
  Pedido del usuario (2026-12-30); cuántas demostraciones van con cada altura se decide al grabar.
- **Mantel:** 10 texturas sacadas de las fotos, con las arrugas reales.
- **Cámara:** la D435i ve el centro cian y los bordes rosados. Se midió y se aplica igual, más su afilado, su nivel de negro y su ruido.
- **Curva de tono lineal** en todo el mundo: la del simulador (ACES) oscurecía hasta 3 veces los tonos oscuros.
- **Rastro del DLSS:** al cambiar de demostración quedaba una marca de la escena anterior por cientos de cuadros. Se borra en cada cambio.

## 1. Qué había y qué se probó

Mundo anterior: `DomeLight` con `others/backgrounds/grasslands_sunset_4k.exr` (97 MB) y un `DistantLight` fijo.

Prueba sobre la celda nueva, en la portátil (RTX 4060), sin guardar nada en el USD:

| Qué | Resultado |
|---|---|
| Fondo anterior | Funciona. Va **sin rotación** (identidad): con la orientación del mundo anterior, el horizonte sale vertical |
| Sol, nubes, sombra de hojas, hojas que tapan | Se ven bien en la cámara de la muñeca |
| Costo por cuadro (hoy 17,0 ms) | sol moviéndose 17,6; 170 hojas quietas 16,9; **170 hojas con viento 22,2**; 900 partículas moviéndose 18,0 |
| Niebla de RTX (`/rtx/fog`, `omni:rtx:fog`) | **No actúa** en el modo de render que usamos. El polvo se compone con la profundidad de la cámara |
| Polvo compuesto, en CPU y sin optimizar | 204 ms por imagen: hay que pasarlo a la GPU (hay 33 ms por imagen) |
| Mediodía y nublado con el cielo de atardecer | La mesa queda bien, pero el cielo no corresponde (oscuro o rosado) |

La cámara de la muñeca mira hacia abajo y **casi nunca ve el horizonte**. El fondo actúa sobre todo como luz y reflejos.

## 2. Qué varía y cuánto

Rangos iniciales, para calibrar mirando las imágenes. «Episodio» = se sortea al empezar; «continuo» = cambia durante la demostración.

| Factor | Qué cambia | Rango inicial |
|---|---|---|
| **Sol** (episodio) | altura, dirección, color, fuerza | 10–75°; 0–360°; 3500–6500 K; relación sol/cielo 0–8 |
| **Nubes** (episodio y continuo) | sol directo o difuso; una nube que pasa | tamaño aparente 0,5–20°; baja la luz a 30–100 % en 1–4 s |
| **Sombras** (continuo) | follaje sobre la mesa, alguien que pasa | 0–40 % de la mesa en sombra |
| **Cámara** (continuo) | exposición y balance de blancos automáticos, con retardo, como la D435i | hasta 2 % de píxeles quemados |
| **Fondo** (episodio) | giro del cielo | 0–360° |
| **Oclusión** (episodio y continuo) | hojas sobre la herramienta y delante de la cámara | herramienta visible ≥ 70 % |
| **Viento** (continuo) | mece el follaje y su sombra, arrastra hojas sueltas, vibra la cámara | ráfagas de 0,5–2 Hz; vibración ≤ 0,5 mm y 0,2° |
| **Polvo** (episodio y continuo) | bruma leve, motas cerca del lente | transmisión 0,85–1 a 0,8 m; 0–15 motas |

Reglas para que las demostraciones sigan siendo correctas:

- Ninguna hoja a menos de 4 cm del punto de sujeción ni delante de él en los últimos 10 cm del descenso.
- **Desde el 2026-12-31 (observación del usuario):** las hojas y los papeles se apoyan, no atraviesan nada y no están donde cierra la garra; las que quedan sobre la herramienta se mueven con ella y tapan
  a lo sumo el 30 % (`tools/sim/celda_xarm5/leaves.py`; se comprueba con `check_leaves.py`).
- El viento **no mueve la herramienta**: pesa cientos de gramos.
- La vibración va solo en la imagen. El estado del robot no la ve, igual que en la realidad.
- El experto usa la pose exacta, así que ningún efecto cambia sus movimientos.

**Recomendado además: superficie de la mesa y pose de la cámara.** En un estudio con robot real (Xie et al., *Decomposing the
Generalization Gap in Imitation Learning for Visual Robotic Manipulation*), el éxito pasó de 91,7 % a 83,3 % con luz nueva, pero a
52,8 % con otra superficie de mesa y a 45,8 % con otra pose de cámara. Propuesta: mantel con otras arrugas, manchas y tonos, y cámara
a ± 3 mm y ± 1° de su posición. Son otra tarea y otro robot: orienta la prioridad, no predice nuestros números.

## 3. Cómo se construye

- **Nodo «environment»** en el Node Graph del USD (`/World/Control/environment`), como la caja de control: todo queda dentro del mundo.
- **Una semilla por episodio.** Con la misma semilla sale el mismo ambiente. El sorteo usa la secuencia de Halton, como las posiciones
  de la herramienta, para cubrir bien los rangos con pocos episodios.
- **Por ROS:** `/sim/environment/command` (semilla, escena y condiciones) y `/sim/environment/state` (valores aplicados). El recolector
  guarda esos valores en cada episodio.
- **Opciones y no niveles** (2026-12-31): cada factor tiene las suyas (`full_sun`, `low_sun`…) y la receta dice cuántas de cada una.
- **Parámetros** en `tools/sim/celda_xarm5/environment_params.yaml`; nada fijo en el código.
- La imagen pasa por un paso de cámara en la GPU (exposición, blancos, polvo) antes de publicarse en el mismo tópico.

**Mezcla para los datos:** un ambiente nuevo en **cada** demostración; 50 % `real_table`, porque el robot real está ahí, y 50 %
`outdoor`, con los porcentajes de la receta. En la simulación de ese estudio, pasar de 5 a 100 ambientes de entrenamiento
bajó la brecha de 0,4 a menos de 0,1.

## 4. Fases

| Fase | Trabajo | Listo cuando |
|---|---|---|
| A1. Fondo | Cielo del mundo anterior, suelo hasta el horizonte, nodo «ambiente» con semilla y niveles | El nivel 0 no cambia la imagen actual (≤ 1 nivel de color) |
| A2. Luz | Sol, nubes, exposición y blancos automáticos | 100 semillas: ninguna imagen negra ni con más de 2 % de píxeles quemados; ArUco detectados en ≥ 95 % sin oclusión |
| A3. Sombras y oclusión | Follaje, hojas sueltas, límite de visibilidad medido con la máscara de la herramienta | Herramienta visible ≥ 70 % en las 100 semillas |
| A4. Viento | Movimiento del follaje, hojas arrastradas, vibración de la imagen | Video revisado por el usuario |
| A5. Polvo | Bruma y motas en la GPU | ≤ 3 ms por imagen |
| A6. Mesa y cámara (si se aprueba) | Manteles y pose de la cámara | Los valores quedan guardados por episodio |
| A7. Cierre | Prueba completa, video, documentación y paquete (sube de 31 a ~130 MB por el cielo) | `check_ros_flow.py` 7/7 en los 4 niveles; misma semilla = misma imagen (≤ 2 niveles de color); ≥ 1,0 veces el tiempo real en la portátil |

**Para medir después el modelo:** 5 condiciones fijas (laboratorio, sol fuerte, sombra de hojas, oclusión, polvo) con las mismas
posiciones y semillas, para saber cuál falla y no solo el promedio. Entra con los datos (F6), cuando el usuario lo pida.

**Reparto:** esto se hace en la portátil. El escritorio sigue con el escaneo. De su lista, el mantel y la luz (tarea 7) pasan a A2 y A6;
conserva el ruido de la profundidad y el IMU (tarea 6).

## 5. Lo que se preguntó (respondido arriba)

1. **Cielos:** solo el del mundo anterior, o sumar 3 o 4 más (mediodía, nublado) de una biblioteca libre. Recomendado: sumarlos; se
   revisa la licencia de cada uno antes de usarlo.
2. **Mesa y cámara (A6):** recomendado incluirlas.
3. **Parte de laboratorio:** 25 % propuesto; el usuario eligió 50 % (§0).
4. **Otras herramientas en la mesa como distracción:** no está pedido. En los ensayos reales el modelo se confundió con un objeto
   naranja; se puede agregar cuando estén las cinco escaneadas.

## 6. Riesgos

- **Demasiada variación** puede empeorar el aprendizaje: por eso los niveles y los factores por separado.
- **Exterior simulado no es exterior real:** no hay fotos reales de la celda al aire libre. Una docena de imágenes con la D435i en el
  patio serviría para calibrar los rangos.
- **Velocidad en el escritorio:** está en ahorro de energía y hoy va a 0,5 veces el tiempo real; las hojas con viento son lo más caro.
