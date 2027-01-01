# Demostradores expertos para la tarea nueva (2026-12-30)

**Pregunta:** ¿qué controlador debería generar las demostraciones de «aproximarse y cerrar el gripper», para sustituir o acompañar al PID
actual? Todavía no se graba nada: es la propuesta, un ensayo en números y una prueba en el simulador.

## 1. Qué debe tener un buen experto para imitación

1. **Que la acción dependa de lo observado, no del reloj.** Dos situaciones iguales deben dar la misma acción. Belkhale et al. [1] lo
   llaman divergencia de acción. Zhu et al. [2] muestran que los planificadores por muestreo (RRT) dan demostraciones de alta entropía
   que empeoran la política, y que la consistencia ayuda.
2. **Que la cámara vea lo que decide la acción.** El experto conoce la pose exacta; la política, no. Si el experto pierde de vista la
   herramienta, enseña algo que no se puede aprender de la imagen (brecha de imitación, Weihs et al. [3]).
3. **Suave y sin pausas,** dentro de los límites del puente.
4. **Que enseñe a corregir:** ruido durante la demostración (DART, Laskey et al. [4]).
5. **Que se pueda ejecutar en el xArm5:** el puente manda poses (servo cartesiano). El control de impedancia del fabricante pide su sensor
   de fuerza, que el brazo no tiene.

## 2. Candidatos

| Experto | Base | A favor | En contra |
|---|---|---|---|
| PID por fases (actual) | control clásico | muy predecible, ya funciona | tirones, pausas entre fases, no cuida la vista |
| **Campo dinámico autónomo con visibilidad** | *Geometric Fabrics*, Van Wyk et al. [5]; servo visual, Chaumette y Hutchinson [6] | depende solo del estado, suave, reactivo, barato | hay que ajustar el campo |
| **MPC con visibilidad** | Chan et al. [7]; PAMPC, Falanga et al. [8]; acados [9]; MPPI, Williams et al. [10] | límites, choques y vista como restricciones explícitas; ya se imitó un MPC en ICRA (Reske et al. [11]) | más trabajo; mal formulado, su acción varía más |
| Mínima sacudida / Ruckig | Flash y Hogan [12]; Berscheid y Kröger [13] | movimiento parecido al humano, muy suave | sigue un reloj: dos estados iguales pueden tener acciones distintas |
| cuRobo | Sundaralingam et al. [14] | choques en escenas llenas | aquí el camino está libre; plan completo por episodio |
| Impedancia cartesiana | Hogan [15] | contacto suave | no ejecutable en este brazo sin sensor de fuerza |

## 3. Ensayo en números

`experiments/expertos/2026-12-30/` (200 posiciones de herramienta, límites del puente de 0,15 m/s y 1 rad/s, muñeca de 18°). Medianas:

| | PID actual | Mínima sacudida | Optimizada con visibilidad | **Campo autónomo** |
|---|---|---|---|---|
| Tiempo con el punto de sujeción a la vista | 67 % | 100 % | 100 % | **100 %** |
| Sacudida (m/s³) | 8,2 | 0,03 | 0,38 | **0,29** |
| Duración (s) | 8,2 | 10,2 | 10,2 | **7,4** |
| Tiempo quieta | 9 % | 19 % | 3 % | 7 % |
| Acción no predecible (menos es mejor) | **0,08** | 0,15 | 0,25 | 0,13 |

- El PID es el más predecible, pero pierde de vista la herramienta un tercio del camino: endereza la garra apenas parte, y la cámara
  mira 18° hacia ella.
- Planear la trayectoria entera (columna 4) no basta: es la acción más difícil de predecir. Por eso un MPC debe correr **en lazo cerrado y
  con un costo que no dependa del tiempo**.
- El campo autónomo es el mejor equilibrio.

**Límites:** es cinemática pura, sin simulador, imágenes ni política entrenada. El PID es una versión simplificada del recolector actual.
«Acción no predecible» se mide con vecinos cercanos, y es un indicio, no el éxito de una política.

### En lazo cerrado, en el simulador (2026-12-30)

Con el driver y el puente reales, 80 intentos con las mismas posiciones y ambientes (`experiments/expertos/2026-12-30_lazo_cerrado/`):

| | PID actual | Campo autónomo |
|---|---|---|
| Herramienta sujeta (se levanta 4 cm para comprobarlo) | 40/40 | 40/40 |
| Tiempo con el punto de sujeción a la vista | 69–70 % | **100 %** |
| Sacudida (m/s³) | 8,2–8,3 | **0,25** |
| Duración (s) | 8,0–8,1 | **7,1–7,4** |

Confirma el ensayo en papel. Los dos cumplen la tarea; la diferencia está en lo que vería y aprendería la política.

## 4. Propuesta

1. **Experto principal: campo autónomo con visibilidad.** La inclinación se elige en cada instante para que el punto de sujeción quede en
   la zona central; al final, un embudo vertical y cierre del gripper con pausa corta. El embudo no sube más allá de una extensión cómoda del
   brazo (hombro a muñeca de 0,52 m; con el codo recto son 0,64): sin ese tope, con un punto de sujeción alto (rociador parado, a 26 cm de la mesa) el brazo
   subía por encima de HOME3 mientras avanzaba, el codo quedaba casi recto y la caja se detenía por velocidad articular (C24) en el 26–41 % de las posiciones
   (`experiments/celda_xarm5/2026-12-30_ensayo_herramientas_refinadas/`).
2. **Segundo experto: MPC con visibilidad, en lazo cerrado,** para la comparación de la tesis. Mismo objetivo, con choques y límites
   explícitos.
3. **El PID se conserva como línea base,** con las mismas posiciones, ambientes y semillas.
4. **Ruido y correcciones** en una parte de las demostraciones (DART). Como el campo responde desde cualquier estado, también puede
   corregir a la política después (DAgger, Ross et al. [16]).
5. **Se decide con políticas entrenadas,** no con esta tabla: mismos episodios por experto, misma receta y prueba pareada.

No recomiendo RRT ni mezclar los tres expertos en un solo dataset antes de compararlos: la mezcla sube la inconsistencia.

**Siguiente paso, cuando estén las herramientas:** programar el campo como nodo de ROS que publica `target_frame`, igual que la política,
y probarlo en la celda con el ambiente variable. Sirve también en el robot real.

## 4b. El experto y su propio cuerpo (2027-01-01)

El campo decide la pose de la brida; una cinemática inversa la lleva a las juntas con el acople, la cámara y la garra como parte del robot (`visuomotor_bringup/self_collision.py`). En cada ciclo, si el paso pedido acerca demasiado
dos partes, resuelve un problema cuadrático con tres incógnitas: cuánto avanzar por la línea pedida (`s`), cuánto inclinar (`δθ`) y cuánto girar (`δψ`).

```
mín   w_s (1 − s)² + w_θ ((δθ − δθ_d)/δ)² + w_ψ ((δψ − δψ_d)/δ)²
s.a.  ∇d_i · J⁻¹ [s·δp, δθ, δψ] ≥ −α Δt (d_i − d_mín)        para cada par de partes a menos de 45 mm
      |δq| ≤ q̇_máx Δt (y su aceleración),   q_mín ≤ q + δq ≤ q_máx,   |θ − θ_pedida| ≤ 15°
```

- La restricción sobre la distancia `d_i` es el amortiguador de velocidad de Faverjon y Tournassoud [17], que hoy se escribe como función de barrera de control en tiempo discreto [18]: lo que sobra por encima de los 15 mm se gasta de
  a poco. Se resuelve con el método dual de Goldfarb e Idnani [19], y el paso solo se acepta si las distancias verdaderas, no las linealizadas, cumplen.
- Las distancias salen de las mallas (un campo de distancia por eslabón). Su error del lado inseguro se mide par a par y se descuenta; después de eso, FCL [20], la librería de choques de MoveIt, encontró 0,8 mm como mucho en
  miles de posturas al azar, y ningún contacto que el modelo no viera.
- El brazo tiene cinco ejes: una pose completa de la garra tiene una sola postura en la zona de trabajo. La libertad está en el camino, no en la pose final; las poses finales que no caben se descartan al sortear.

## 5. Referencias (versión publicada)

1. Belkhale, Cui, Sadigh. *Data Quality in Imitation Learning*. NeurIPS 2023.
2. Zhu et al. *Should We Learn Contact-Rich Manipulation Policies From Sampling-Based Planners?* IEEE RA-L 10(6), 2025. 10.1109/LRA.2025.3564701
3. Weihs et al. *Bridging the Imitation Gap by Adaptive Insubordination*. NeurIPS 2021.
4. Laskey et al. *DART: Noise Injection for Robust Imitation Learning*. CoRL 2017, PMLR 78:143–156.
5. Van Wyk et al. *Geometric Fabrics: Generalizing Classical Mechanics to Capture the Physics of Behavior*. IEEE RA-L 7(2), 2022. 10.1109/LRA.2022.3143311
6. Chaumette, Hutchinson. *Visual servo control. I. Basic approaches*. IEEE RAM 13(4), 2006. 10.1109/MRA.2006.250573
7. Chan et al. *Collision-free visual servoing of an eye-in-hand manipulator via constraint-aware planning and control*. ACC 2011. 10.1109/ACC.2011.5991008
8. Falanga et al. *PAMPC: Perception-Aware Model Predictive Control for Quadrotors*. IROS 2018. 10.1109/IROS.2018.8593739
9. Verschueren et al. *acados: a modular open-source framework for fast embedded optimal control*. Math. Prog. Comp. 14, 2021. 10.1007/s12532-021-00208-8
10. Williams et al. *Information-Theoretic Model Predictive Control*. IEEE T-RO 34, 2018. 10.1109/TRO.2018.2865891
11. Reske et al. *Imitation Learning from MPC for Quadrupedal Multi-Gait Control*. ICRA 2021. 10.1109/ICRA48506.2021.9561444
12. Flash, Hogan. *The coordination of arm movements*. J. Neurosci. 5(7), 1985. 10.1523/JNEUROSCI.05-07-01688.1985
13. Berscheid, Kröger. *Jerk-limited Real-time Trajectory Generation with Arbitrary Target States*. RSS 2021. 10.15607/RSS.2021.XVII.015
14. Sundaralingam et al. *CuRobo: Parallelized Collision-Free Robot Motion Generation*. ICRA 2023. 10.1109/ICRA48891.2023.10160765
15. Hogan. *Impedance Control: An Approach to Manipulation: Part I*. J. Dyn. Syst. Meas. Control 107, 1985. 10.1115/1.3140702
16. Ross, Gordon, Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*. AISTATS 2011,
    PMLR 15:627–635.
17. Faverjon, Tournassoud. *A local based approach for path planning of manipulators with a high number of degrees of freedom*. ICRA 1987. 10.1109/ROBOT.1987.1087982
18. Ames et al. *Control Barrier Functions: Theory and Applications*. ECC 2019. 10.23919/ECC.2019.8796030
19. Goldfarb, Idnani. *A numerically stable dual method for solving strictly convex quadratic programs*. Mathematical Programming 27, 1983. 10.1007/BF02591962
20. Pan, Chitta, Manocha. *FCL: A general purpose library for collision and proximity queries*. ICRA 2012. 10.1109/ICRA.2012.6225337
