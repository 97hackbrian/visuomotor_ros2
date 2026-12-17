# Modelos T (T1–T7): composición, respaldo bibliográfico y resultados

> Última actualización: 2026-12-14. Fuentes primarias: `config.json` y `training_meta.json` de
> `deploy/jetson/models/<ID>/`, el código de `visuomotor_core/visuomotor_core/models/`, los planes
> `docs/plans/plan_generalizacion_altura.md`, `plan_generalizacion_altura_f0_modelo.md` y `diseno_5b_nube_entrada.md`, y
> los informes de reproducción `experiments/replay_v8v9fd_*`. Si este documento y esas fuentes discrepan, mandan las
> fuentes.

## 1. Qué son

Los T son siete variantes de la misma Diffusion Policy, entrenadas con el mismo dataset (v8 + v9 + Free-Drive) para que
la política funcione con la herramienta a distintas alturas. Se distinguen solo en dos factores:

- **Qué estado del robot recibe la red:** completo (R0), ninguno (R1) o completo con la altura z apagada al azar (R2).
- **Cómo se usa la profundidad:** nada, supervisión geométrica auxiliar solo en entrenamiento (5a) o nube de puntos como
  entrada (5b).

Todos ven la misma imagen RGB de la cámara de la muñeca y predicen el mismo bloque de acciones.

## 2. Tabla resumen

| Modelo | Estado del robot | Profundidad | Condición por cuadro | Época | Fallas offline (s0/s1/s2) | Latencia Jetson |
|---|---|---|---|---|---|---|
| **T4** | R0: completo (8 D) | — | imagen 64 + estado 8 | 40 | 10 / 11 / 11 | 72,0 ms |
| **T1** | R1: ninguno | — | imagen 64 | 35 | 9 / 9 / 11 | 72,0 ms |
| **T3** | R2: z apagada con p = 0,5 | — | imagen 64 + estado 8 + indicador 1 | 35 | 10 / 9 / 12 | 72,4 ms |
| **T7** | R0: completo | 5a: geometría auxiliar | igual que T4 | 30 | **8 / 7 / 9** | 72,7 ms |
| **T2** | R1: ninguno | 5a: geometría auxiliar | igual que T1 | 30 | 10 / 11 / 14 | 73,1 ms |
| **T5** | R1: ninguno | 5b: nube de entrada | imagen 64 + nube 64 + indicador 1 | 40 | 12 / 11 / 15 | 72,6 ms |
| **T6** | R2: z apagada | 5b: nube de entrada | R2 + nube 64 + indicador 1 | 40 | 11 / 12 / 13 | 73,1 ms |
| e125 (referencia) | completo, solo datos v8 | — | como T4 | 125 | 18 (una semilla) | — |

- **Matriz del diseño:**

  | Estado \ profundidad | Sin profundidad | 5a (solo entrenamiento) | 5b (entrada) |
  |---|---|---|---|
  | R0 completo | T4 | T7 | — |
  | R1 sin estado | T1 | T2 | T5 |
  | R2 dropout de z | T3 | — | T6 |

- **Fallas offline:** demos de validación sin parar más paradas prematuras de más de 1 s, sobre las 48 demos, con la
  ruta de la Jetson (5 pasos DDIM, parada 0,60 × 5) y tres semillas. Menos es mejor. Las diferencias de 1–2 demos están
  dentro del ruido.
- **Latencia:** una inferencia con CUDA Graph y 5 pasos DDIM, medida en la Jetson el 2026-12-14. La nube de T5 y T6
  agrega 0,94 ms de preprocesamiento. Sin CUDA Graph son 115–124 ms.
- **Condición por cuadro:** lo que recibe la U-Net por cada uno de los 2 cuadros observados (`n_obs_steps` 2). Sale de
  `diffusion_policy.py:341`.

## 3. Reproducción offline: ranking y semillas

### 3.1 Qué se mide

- **Qué se reproduce:** las 48 demos de validación, que ningún modelo vio al entrenar: 23 v8, 20 v9 y 5 Free-Drive.
  Cada demo se recorre con la misma ruta que usa la Jetson: 5 pasos DDIM, 3 acciones ejecutadas por inferencia y parada
  con done ≥ 0,60 durante 5 pasos. Es offline: el brazo no se mueve; la política ve las imágenes y el estado grabados.
- **Falla:** la demo termina sin que la política pare (**sin parar**), o la política para más de 1 s antes del final de
  la demo (**prematura**). Menos es mejor.
- **Error de parada:** distancia entre el punto donde la política para y el final de la demo, en las demos donde para.
- **Criterio, fijado antes de ver los resultados:** menos fallas; si empatan, menor mediana del error de parada; si
  siguen empatados, menor p90.

### 3.2 Ranking

| Puesto | Modelo | Fallas s0 / s1 / s2 | Media (de 48) | Sin parar (media) | Prematuras (media) | Error de parada, mediana s0 / s1 / s2 (mm) |
|---|---|---|---|---|---|---|
| 1 | **T7** (R0 + 5a) | 8 / 7 / 9 | **8,0** (17 %) | 0,7 | 7,3 | 17,4 / 14,1 / 17,9 |
| 2 | T1 (R1) | 9 / 9 / 11 | 9,7 (20 %) | 2,0 | 7,7 | 17,9 / 16,4 / 18,0 |
| 3 | T3 (R2) | 10 / 9 / 12 | 10,3 (21 %) | 3,3 | 7,0 | 16,7 / 13,9 / 17,9 |
| 4 | T4 (R0) | 10 / 11 / 11 | 10,7 (22 %) | 2,3 | 8,3 | 17,7 / 16,4 / 16,1 |
| 5 | T2 (R1 + 5a) | 10 / 11 / 14 | 11,7 (24 %) | 2,7 | 9,0 | 17,4 / 16,6 / 18,3 |
| 6 | T6 (R2 + 5b) | 11 / 12 / 13 | 12,0 (25 %) | 4,7 | 7,3 | 16,0 / 15,0 / 18,2 |
| 7 | T5 (R1 + 5b) | 12 / 11 / 15 | 12,7 (26 %) | 3,3 | 9,3 | 16,9 / 13,4 / 19,0 |
| — | e125 (solo v8) | 18 (solo s0) | 18 (38 %) | 10 | 8 | — |

- **Lectura:**
  - T7 es el único que no pasa de 9 fallas en ninguna semilla, y casi nunca se queda sin parar.
  - T1, T3 y T4 quedan a 2–3 fallas.
  - T2, T6 y T5 van detrás. T6 (R2 + 5b) es el que más se queda sin parar.
  - e125, entrenado solo con v8, falla en 18 de 48: más del doble que T7 y 5–10 más que cualquier T, sobre todo en
    las demos v9 (7 de sus 10 sin parar). Es la ganancia de los datos v9 + Free-Drive (pregunta P1).
- **La mayoría de las fallas son prematuras,** no "sin parar". En el robot una prematura suele terminar cerca de la
  herramienta: de las 7–9 prematuras de T1 y T3, 6–7 paran a ≤ 50 mm del final de la demo. Por eso el éxito en el
  robot se mide por distancia y no por esta falla (`docs/plans/plan_evaluacion_robot_real.md` §3–4.5).
- **Fuentes:** `experiments/replay_v8v9fd_T1_T3/README.md`, `replay_v8v9fd_T4_T5_T6/README.md` y
  `replay_v8v9fd_T2_T7/README.md`.

### 3.3 Las semillas

- **Qué son:** Diffusion Policy genera cada bloque de acciones partiendo de ruido gaussiano aleatorio y quitándolo
  en 5 pasos. La **semilla** fija ese azar: con la misma semilla, el mismo modelo y la misma demo dan exactamente el
  mismo resultado. Cambiar la semilla es como repetir el intento con otra "tirada de dados" de la difusión.
- **Por qué tres:** con una sola semilla no se sabe cuánto del resultado es el modelo y cuánto es suerte. Las semillas
  0, 1 y 2 reproducen las mismas 48 demos con el mismo checkpoint; lo único que cambia es el ruido inicial.
- **Cuánto pesa la suerte:** un mismo modelo varía entre 2 y 4 fallas de una semilla a otra (T7 7–9, T5 11–15). Por
  eso una diferencia de 1–2 fallas entre dos modelos no es significativa. Con 48 demos, 8 fallas (T7) son un 17 % con un
  IC de Wilson al 95 % de 9–30 %, y 13 (T5, redondeado) un 27 % (17–41 %): los intervalos se solapan.
- **Sesgo de la semilla 0:** la época de cada modelo se eligió mirando solo la semilla 0, así que en la época elegida
  la semilla 0 tiende a salir mejor de lo que es. Las semillas 1 y 2 se corrieron después, solo en la época ganadora, y
  son la estimación sin ese sesgo.
- **Relación con el robot:** en el robot no hay semilla fija; cada intento es una tirada nueva. La dispersión entre
  semillas anticipa cuánto puede variar un modelo de un intento a otro en la misma posición.

## 4. Lo común a todos

| Elemento | Valor |
|---|---|
| Dataset | `demonstrations_real_v8v9fd_xarm5.zarr`: 469 demos y 165 978 cuadros (v8 230 a mano con DROID, v9 204 a otras alturas con DROID, Free-Drive 35 con encoders) |
| Copia congelada | `_2026-12-06b` (T2–T7). T1 usó `_2026-12-06`, con 47 demos v9 con la z 10,4 cm baja (§8) |
| Partición | 421 demos de entrenamiento y 48 de validación (23 v8, 20 v9, 5 Free-Drive), por episodio |
| Imagen | RGB 256 × 256 de la D435i en la brida; recorte aleatorio a 224; *color jitter* (brillo 0,3, contraste 0,4, saturación 0,5, tono 0,08) |
| Codificador visual | ResNet-18 con GroupNorm y Spatial Softmax → 64 D por cuadro [1] |
| Red de difusión | U-Net 1D con FiLM, horizonte 16, 2 cuadros observados [1] |
| Acción | 16 × 9: posición, cuaternión, pinza y *done*; representación `relative_ee`, relativa al efector, como UMI [2] |
| Entrenamiento | batch 64, lr 1e-4 con 500 pasos de calentamiento, EMA de los pesos; *dropout* del estado crudo p = 0,15 en todos |
| Inferencia en la Jetson | 5 pasos DDIM con CUDA Graph, 3 acciones ejecutadas por inferencia, parada automática con done ≥ 0,60 durante 5 pasos |

El `config.json` de cada modelo dice 10 pasos y 8 acciones ejecutadas. La Jetson los cambia por 5 y 3 en sus parámetros
de despliegue.

## 5. Los factores y su respaldo

### R0, estado completo (T4, T7)

- **Qué:** la red recibe la pose del TCP (posición, cuaternión y pinza, 8 D) junto con la imagen. Es la receta del
  modelo e125 que funcionó en el robot.
- **Problema que motiva los demás:** la política puede aprender un "ancla" en la altura de las demos y no generalizar
  cuando la herramienta está más alta o más baja [5].

### R1, sin estado (T1, T2, T5)

- **Qué:** se quita el estado de la condición (`state_conditioning none`): la red decide solo con la imagen. El estado
  se sigue usando para pasar las acciones relativas a absolutas.
- **Respaldo:**
  - Zhao et al. [3]: con acciones relativas y cámara en la muñeca, quitar el estado lleva Diffusion Policy de 0 a
    0,867 de éxito con el objeto a otra altura (y de 0 a 0,533 en horizontal), sin pérdida en el dominio de
    entrenamiento.
  - Kuang et al. [4] documentan que los cambios en la propiocepción entre entrenamiento y despliegue degradan las
    políticas de imitación (artículo retirado de arXiv: ver [4]).

### R2, *dropout* de z (T3, T6)

- **Qué:** el estado sigue entrando, pero en entrenamiento la z se apaga con p = 0,5 por muestra (se pone en su media
  normalizada) y un indicador de 1 bit le dice a la red si está. En inferencia la z siempre está (indicador 1). Código:
  `diffusion_policy.py:690–708`.
- **Por qué:** obliga a la red a estimar la altura desde la imagen sin perder el resto del estado. Es un punto
  intermedio entre R0 y R1.
- **Respaldo:**
  - Kuang et al. [4]: el *dropout* del estado da un resultado intermedio entre "con estado" y "sin estado". Con
    estado, la pérdida de validación es MENOR porque el atajo la baja, así que la pérdida no sirve para elegir época (artículo retirado: ver [4]).
  - El ancla propioceptiva [5] explica por qué la z es la dimensión peligrosa.
  - Apagar solo la z es una variante propia del proyecto: no viene de un paper.

### 5a, geometría auxiliar solo en entrenamiento (T2, T7)

- **Qué:** un decodificador aparte predice la nube de puntos de la escena desde los 64 rasgos de la imagen, los mismos
  que usa la U-Net:
  - el decodificador es una MLP de 2 capas de 512 con ~2,7 M de parámetros;
  - predice 1024 puntos de la escena y 512 del primer plano, en el marco de la cámara;
  - la pérdida es Chamfer;
  - la pérdida total es L = L_dif + w · 0,35 · (L_completa + L_primer plano), con w de 0 a 1 en 12 000 pasos;
  - los objetivos se precalculan de la profundidad (`_geom.zarr`).
- **En inferencia no se usa:** el decodificador no está en la ruta de muestreo, así que T7 y T2 corren igual de rápido
  que T4 y T1.
- **Por qué:** fuerza a los rasgos visuales a codificar la geometría 3D, y con ella la altura, sin cambiar lo que entra
  en el robot.
- **Respaldo:**
  - LEAP [6] reconstruye la nube desde los rasgos RGB, sin el estado y solo en entrenamiento. En el robot real lleva
    Diffusion Policy de 16,7 % a 68,3 % (DP3: 65 %). Usa λ = 0,5, 1024 puntos, Chamfer y 10 épocas de calentamiento.
  - Aquí el calentamiento es de 12 000 pasos, unas 5,2 épocas de 2303 pasos.
  - λ = 0,35 sale de la regla de razón de gradientes medida en este dataset (mediana 0,07; `experiments/replay_v8v9fd_T2_T7/README.md` §2). El plan proponía
    0,5.

### 5b, nube de puntos como entrada (T5, T6)

- **Qué:** además de la imagen, la red recibe una nube de la profundidad alineada:
  - 1024 puntos en el marco de la cámara, sin pose;
  - z entre 0,12 y 1,0 m y corrección de escala 0,986.
- **Codificador:** PointNet ligero sin T-Net ni BatchNorm, como el de DP3 [7]: MLP 3→64→128→256 con LayerNorm,
  *max-pool* con máscara y salida de 64 D (58 944 parámetros). Se concatena a la condición con un indicador de validez.
- **Aumentos de entrenamiento:**
  - huecos de 8–32 px;
  - ruido que crece con z²;
  - escala ±1 %;
  - nube ausente con p = 0,15 por muestra y 0,05 por cuadro.

  Imitan los defectos reales de la D435i: los huecos dañan más que el ruido [9].
- **Respaldo:**
  - DP3 [7]: nubes de puntos simples como representación 3D para Diffusion Policy (cámara fija).
  - iDP3 [8]: nubes en el marco de la cámara para cámaras móviles, el caso de la cámara en la muñeca.
  - Point Cloud Matters [10]: la nube como observación mejora la generalización a cambios de vista y escena.
  - Hsu et al. [11]: la cámara en la mano generaliza mejor que la externa.
  - Rasool et al. [9]: la profundidad del sensor falla por los huecos, de ahí los aumentos.
- **Evidencia en contra:** usar la profundidad como 4.º canal de la imagen tiene evidencia en contra; por eso va como
  nube aparte (`.agents/knowledge/22_depth_input_evaluation.md`).

## 6. Ficha de cada modelo

| Modelo | Corrida (`visuomotor_core/outputs/`) | Programa | Por qué esa época | Observaciones |
|---|---|---|---|---|
| T1 | `train_real_v8v9fd_R1_relative_ee_e150` | 150 épocas, detenida en la 80 | menos fallas offline entre e35 y e80 | **dataset `_2026-12-06`**: 47 demos v9 con la z 10,4 cm baja. Corrida en el portátil |
| T2 | `train_real_v8v9fd_R1_5a_relative_ee_e150` | 150, se colgó en la 110 (checkpoints hasta e100) | menos fallas entre los checkpoints que quedaron | reproducción en el escritorio inestable [§6] |
| T3 | `train_real_v8v9fd_R2_relative_ee_e180` | 180 | menos fallas entre e35 y e180 | corrida en el portátil |
| T4 | `train_real_v8v9fd_R0_relative_ee_e150` | 150 | menos fallas | referencia de T1, T3 y T7 |
| T5 | `train_real_v8v9fd_R1_5b_relative_ee_e150` | 150 | menos fallas | el peor de los T offline |
| T6 | `train_real_v8v9fd_R2_5b_relative_ee_e150` | 150 (reanudada) | menos fallas | — |
| T7 | `train_real_v8v9fd_R0_5a_relative_ee_e150` | 150, se colgó en la 110 | menos fallas entre los checkpoints que quedaron | el mejor offline en las tres semillas |

- **Criterio de época,** fijado antes de ver los resultados: menos fallas; después, menor mediana del error de parada;
  en empate, p90. Informes: `experiments/replay_v8v9fd_T1_T3/`, `replay_v8v9fd_T4_T5_T6/` y `replay_v8v9fd_T2_T7/`.
- **Resultados offline por semilla:** §3.
- **Pesos y sha256:** `deploy/jetson/models/README.md`.

## 7. Qué compara la campaña en el robot

| Pregunta | Comparación |
|---|---|
| P1. ¿Generalizan los datos v9 + Free-Drive a otras alturas? | T4 vs e125 |
| P2. ¿Ayuda quitar el estado (R1) o su z (R2)? | T1 vs T4; T3 vs T4 |
| P3. ¿Ayuda la profundidad como entrada (5b)? | T5 vs T1; T6 vs T3 |
| P4. ¿Ayuda la geometría auxiliar (5a)? | T2 vs T1; T7 vs T4 |

Diseño, criterios de éxito y orden: `docs/plans/plan_evaluacion_robot_real.md`.

### Resultados en el robot hasta ahora

- **2026-12-07 (exploratorio, solo T1 y T3),** según `experiments/xarm5_real_trials/2026-12-07/summary.md`:
  - parada automática en 11 de 11 intentos;
  - sobre la herramienta en 10 de 11: T1 3/4 y T3 7/7;
  - en modo libre, el done cruzó el umbral en T3 18/26 y en T1 1/5.

  `NOTES.md` y `.agents/STATE.md` dicen 8/8; vale el `summary.md`.
- **2026-12-14 (campaña H0-10 en curso):** los intentos están en `experiments/xarm5_real_trials/2026-12-14/`. El
  resumen con IC queda pendiente de la revisión de la sesión. En los primeros 7 intentos del programa (c5·0 y c8·0),
  T1, T3, T7 y T4 pararon solos sobre la herramienta.

## 8. Advertencias

- **T1 no usó la misma copia de datos** que los demás T (§4). La comparación T1 vs T4 mezcla el efecto de R1 con el de
  esas 47 etiquetas.
- **T2 y T4–T7 se reprodujeron offline en el escritorio,** con fallos de hardware probables (SIGSEGV y SIGILL en el
  i9-13900K). Sus cifras offline son menos firmes que las de T1 y T3 (`experiments/replay_v8v9fd_T2_T7/README.md` §8).
- **T2 y T7 no completaron el programa de 150 épocas** (cuelgue en la 110). Se eligió e30 entre los checkpoints que
  quedaron.
- **λ de 5a:** el plan y el conocimiento 22 dicen 0,5; los modelos entrenados usan 0,35.

## Referencias

1. C. Chi et al., «Diffusion Policy: Visuomotor Policy Learning via Action Diffusion», RSS 2023 / IJRR 2024,
   arXiv:2303.04137. PDF: `bio/action_diffusion.pdf`.
2. C. Chi et al., «Universal Manipulation Interface: In-The-Wild Robot Teaching Without In-The-Wild Robots», RSS
   2024, arXiv:2402.10329. PDF: `bio/umi.pdf`.
3. J. Zhao, W. Lu, D. Zhang, Y. Liu, Y. Liang, T. Zhang, Y. Cao, J. Xie, Y. Hu, S. Wang, J. Guo, D. Wang y Y. Gao,
   «Do You Need Proprioceptive States in Visuomotor Policies?», 2025, arXiv:2509.18644.
4. F. Kuang et al., «Adapt Your Body: Mitigating Proprioception Shifts in Imitation Learning», 2025,
   arXiv:2506.23944. **Retirado por el autor** (v2, 1 de julio de 2025, «Need further modification»): solo queda el
   resumen y la página del proyecto (proprioception-shift.github.io). No citarlo como resultado establecido.
5. Malili, «Imitation Policies Learn a Proprioceptive Anchor: A Predictive Law for Perception Noise and Its
   Closed-Loop Cost», 2026, arXiv:2611.17658.
6. Fang et al., «LEAP: Making Privileged Geometry Supervision Effective for Visuomotor Learning», 2026,
   arXiv:2610.07015.
7. Y. Ze et al., «3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations», RSS
   2024, arXiv:2403.03954. PDF: `bio/dp3d.pdf`.
8. Y. Ze et al., «Generalizable Humanoid Manipulation with 3D Diffusion Policies» (iDP3), 2024, arXiv:2410.10803.
9. I. Rasool et al., «Why Does Sensor Depth Fail Learned Manipulation Policies? Finding the Failure Mode with
   ACT», 2026, arXiv:2611.33352.
10. H. Zhu et al., «Point Cloud Matters: Rethinking the Impact of Different Observation Spaces on Robot Learning»,
    NeurIPS 2024 (Datasets and Benchmarks), arXiv:2402.02500.
11. K. Hsu et al., «Vision-Based Manipulators Need to Also See from Their Hands», ICLR 2022, arXiv:2203.12677.

Las referencias 3–6 y 8–11 no tienen PDF en `bio/`. Títulos completados el 2026-12-14 con la búsqueda en arXiv y en
las páginas de los proyectos. Falta la lista completa de autores de [5], [6] y [9]: copiarla del PDF antes de llevarlas
a un artículo.
