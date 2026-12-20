# 26 · Campaña DPPO en simulación v2: diseño, ejecución y resultados (2026-12-17 → 2026-12-20)

Registro experimental completo de la campaña que alimentó `informe_final_visuomotor_cd.tex` (Ciencia de Datos, entrega
2026-12-20). Complementa el conocimiento 25 (fidelidad del entorno, operación y velocidad) y el 24 (Isaac Sim rootless).
Las cifras salen de los CSV versionados; las rutas son relativas a la raíz del repositorio.

## 1. Pregunta y diseño

- **Pregunta:** ¿cambia la tasa de éxito de la DP base `train_500_dataV7_fixed` al ajustarla con DPPO en simulación,
  dentro de la zona de las demostraciones (ID) y fuera de ella (OOD-cerca, OOD-lejos)?
- **Poses preregistradas:** `experiments/rl_sim_v2/eval_poses/v1/eval_poses.json`, con 100 de test y 30 de
  validación por nivel. Fijadas antes de entrenar y validadas en la simulación (38 de 567 candidatos descartados).
- **Prueba principal:** McNemar exacto pareado por nivel, con la diferencia y su IC de Newcombe y corrección de Holm sobre los 3
  niveles; tasas con IC de Wilson. Herramienta: `tools/sim/analyze_rl_eval.py`.
- **Condición de comparación:** mismo equipo (`practicas-Disc`, RTX 4090) y mismo N = 3 de simulaciones en el
  entrenamiento y en las dos evaluaciones de test, con números aleatorios comunes por (semilla, pose, macro-paso) vía
  crc32: un subconjunto de poses conserva los mismos números.
- **Regla de parada (preregistrada):** 300 iteraciones o 2026-12-19 12:00 -03, lo que ocurra primero. Se evalúa `last/`,
  sin elegir puntos de control con poses de test.
- **Diseño 2×2 de validación** (aprobado por el usuario el 2026-12-18, `experiments/rl_sim_v2/eval_2x2_val/README.md`):
  modelo (base, DPPO) × escena (actual `new_world_3.usda`, reconstruida `new_world_3_v7layout.usda`), en las 30 poses ID
  de validación, en el portátil con una simulación. Tres contrastes con Holm: escena en la base, DPPO en la actual y
  DPPO en la reconstruida. La interacción solo se describe.

## 2. Hallazgo previo: la escena cambió después de grabar v7

- La base rendía 8/30 en validación con el entorno ya corregido. El usuario recordó que había movido el robot o las
  plantas, y que el sol pasó a dar sobre la mesa.
- Se comparó el primer cuadro de 12 demostraciones con la vista actual en HOME:
  - desapareció la reja de arriba a la derecha;
  - la luminancia media subió un 19 % (34 % y 33 % en dos cuadrantes).
- Se reconstruyó la disposición de v7 en una copia de la escena, devolviendo el entorno a su posición relativa al
  robot (`experiments/rl_sim_v2/diagnostics/2026-12-18_scene_v7layout/`, `make_v7layout_stage.py`):
  - luminancia 45,6 frente a 45,7 en v7 y 54,6 en la actual;
  - vuelve la reja;
  - persiste una diferencia en el borde derecho.
- **Base en validación:**

  | Escena | Éxitos | Wilson 95 % |
  |---|---|---|
  | Reconstruida | 25/30 | 66,4–92,7 % |
  | Actual, mismo código (`base_now`) | 9/30 | 16,7–47,9 % |
  | Actual, corrida del 12-17 | 8/30 | — |

  - Reconstruida frente a actual: 16 pares discordantes, todos a favor de la reconstruida (McNemar p = 3,1×10⁻⁵, Holm
    9,2×10⁻⁵).
  - Las dos corridas en la escena actual no se distinguen entre sí: 3 vs 2 discordantes, p = 1.
- Videos en la reconstruida: 6/6 éxitos (`experiments/rl_sim_v2/videos/2026-12-18_v7layout/`).
- **Lección:** antes de atribuir los fracasos a la política o al RL, comparar lo que ve la cámara contra las
  demostraciones. El RL se entrenó en la escena actual, así que su ganancia puede ser adaptación visual.

## 3. Entrenamiento (`practicas-Disc`)

- **Corrida y tamaño:** run `dppo_v7_sim_v2`, desde el 2026-12-18 13:20:57 hasta el 2026-12-19 12:02:32 (22,7 h).
  - Iteración 233 de 300: cortó el plazo; las 5 primeras fueron de calentamiento del crítico.
  - 0 reanudaciones.
  - 431 episodios, 838 358 pasos de simulación (11,6 h simuladas).
  - Ritmo: 345 s por iteración (mediana; p10–p90 301–400).
- **Éxito en el entrenamiento** (con ruido de exploración; descriptivo):
  - 110/431 (25,5 %).
  - Por nivel: ID 97/242 (40,1 %), OOD-cerca 3/60, OOD-lejos 0/85, franja 10/44.
  - ID por quintos: 14/49 en el primero y 22/49 en el último.
  - Caja de v7, por tramos: 19/75 (25 %) hasta la iteración 60, 27/54 (50 %) desde la 181. Fisher p = 0,005;
    tendencia de Cochran-Armitage sobre los 11 bloques p = 0,0045.
  - Anillo exterior: 3/139, en las iteraciones 188, 198 y 217.
- **Estabilidad:**
  - KL aproximada con mediana 2,7×10⁻⁵ (objetivo 0,05); la parada temprana por KL nunca se activó.
  - Fracción recortada: 0,35 en las primeras 20 iteraciones y 0,40 en las últimas 20.
  - Varianza explicada ≤ 0 en 17 iteraciones aisladas, nunca 3 seguidas; mediana 0,82 en las últimas 20.
  - `bc_loss` subió despacio (7,6→9,6×10⁻³).
- **Poses rechazadas por la comprobación del spawn:** 7 (5 inclinadas, 1 elevada, 1 caída). En todas la pose siguiente
  pasó.
- **Código:** `f931be0`. El `-dirty` de `run_config.json` sale de `rl_sim_session.sh:92–95`, que usa
  `git status --porcelain` y por eso cuenta los archivos sin seguimiento. Sin cambios de código: `install/` coincide
  archivo a archivo.
- **Archivos:** `experiments/rl_sim_v2/train_dppo_v7_sim_v2/` (README de procedencia, `train_logs/`, `summary/`, con
  la figura `training_curves_report`). El modelo: `last/` con sha256 `3a10c5ed…684a`. Copia de solo lectura en el portátil:
  `visuomotor_core/outputs/dppo_v7_sim_v2_laptop/last/`. `rl_state.pt` queda en `practicas-Disc`.
- **Plazo:** a las 10:30 del 12-19 el usuario preguntó si alargarlo hasta las 15:00. Recomendé no hacerlo y se mantuvo.
  - Razones: ~30 iteraciones más no cambian la conclusión con ese ruido de evaluación, y alargarlo suma riesgo y una
    desviación del protocolo.
  - Mecánica por si se necesita alguna vez: el supervisor lee `TRAIN_DEADLINE` una sola vez, al arrancar.
  - Para cambiarlo sin reiniciar el nodo: `systemctl --user stop` del supervisor (`KillMode=process`; el trap TERM sale
    con 0 y no dispara `OnFailure`), luego `STOP` a mano a la hora nueva y volver a arrancar la unidad. El supervisor
    salta al siguiente trabajo porque el plazo ya venció y el nodo no corre (líneas 282–286).

## 4. Control intermedio: iter_80 (portátil, validación)

| Celda | iter_80 | Base | Discordantes (rl / base) | p |
|---|---|---|---|---|
| Actual, determinista | 6/30 | 9/30 | 0 / 3 | 0,25 |
| Reconstruida, determinista | 18/30 | 25/30 | 0 / 7 | 0,016 |
| Actual, estocástico (eta 0,5, std 0,04; secundario) | 7/30 | 7/30 | 3 / 3 | 1 |

- En la iteración 80, DPPO era peor que la base en la escena reconstruida. Las curvas de entrenamiento, que ya marcaban
  ~37 % en la caja de v7, no anticiparon eso.
- El muestreo estocástico no cambia el resultado de ninguno de los dos modelos (iter_80 p = 1, base p = 0,63).
- Carpeta: `experiments/rl_sim_v2/eval_iter80/`, con `run_iter80.sh`, `run_stoch.sh` y los CSV.

## 5. Resultados de validación: diseño 2×2 con `last/` (portátil)

| | Actual | Reconstruida |
|---|---|---|
| Base | 9/30 (16,7–47,9 %) | 25/30 (66,4–92,7 %) |
| DPPO, iteración 233 | 12/30 (24,6–57,7 %) | 23/29 (61,6–90,2 %) |

- (1) Escena en la base: 16 / 0, p = 3,1×10⁻⁵, Holm 9,2×10⁻⁵.
- (2) DPPO en la actual: 6 / 3, p = 0,51, Holm 1.
- (3) DPPO en la reconstruida: 2 / 3, p = 1, Holm 1.
  - La pose 007 se excluyó por `sim_timeout` a los 9,25 s, una falla de infraestructura.
  - Contada como fracaso de DPPO queda en 2 / 4, p = 0,69.
- Con DPPO el efecto de la escena se repite: 12 vs 0 discordantes (contraste descriptivo).
- Script: `experiments/rl_sim_v2/eval_2x2_val/analyze_2x2.py` → `stats_2x2.json`. En el informe es la tabla `tab:2x2`.

## 6. Resultado principal: test (300 poses, `practicas-Disc`, N = 3)

| Nivel | Base | DPPO | Pares | Discord. (rl / base) | Δ pp [Newcombe 95 %] | McNemar p | Holm |
|---|---|---|---|---|---|---|---|
| ID | 30/100 | 46/100 | 100 | 22 / 6 | +16,0 [6,0; 25,5] | 0,004 | 0,011 |
| OOD-cerca | 2/98 | 2/100 | 98 | 2 / 2 | 0,0 [−5,3; 5,3] | 1 | 1 |
| OOD-lejos | 0/100 | 0/100 | 100 | 0 / 0 | 0,0 [−3,7; 3,7] | 1 | 1 |

- **Tiempo:** DPPO no es más rápido.
  - En ID, las dos políticas suman éxitos al mismo ritmo hasta ~25 s. Después la base se estanca y DPPO sigue sumando
    hasta ~45 s.
  - En las 24 poses ID con éxito de ambos: Hodges-Lehmann −1,6 s (IC −13,5 a 1,7), Wilcoxon p = 0,42.
  - Log-rank en ID: p = 0,019 (Holm 0,058). Refleja la diferencia en la tasa de éxito, no la rapidez.
- **Contacto en ID:** distancia mínima mediana pinza–objeto de 15 mm (base 28 mm); elevación ≥ 8 cm en 47 episodios
  (base 33).
- **Fuera de la envolvente:** hasta 5 cm fuera, 1,4 % con la base y 1,3 % con DPPO; entre 5 y 10 cm, 0 % con ambos.
- **Archivos:** análisis principal en `experiments/rl_sim_v2/eval_v1/analysis_final/` (CSV combinado
  `rl_test_derived/eval_episodes_d42_rerun_merged.csv`). Sensibilidad con exclusión en `analysis_final_excl/`. La base
  está en `base_test/` y `analysis_base/`.

## 7. Falla de infraestructura en la evaluación de test

- **Qué pasó:** la instancia del dominio 42 perdió la física a mitad de OOD-lejos, desde `ood_far_test_016`
  (2026-12-20 00:41:18Z). Sus 29 episodios restantes:
  - 17 `spawn_invalid (fell)`, con dz ≈ −0,39 m;
  - 10 `dropped` en menos de 5 s, con elevación de hasta 1,04 m y la pinza a ≥ 9 cm del objeto;
  - 1 `sim_timeout`;
  - 1 `success` espurio (115), con la pinza a no menos de 131 mm del objeto.
- **Contaminación del análisis:** también aparecieron 9 episodios con `ood_dist_m` > 0,2 m, porque el objeto ya había
  caído al medir.
- **Decisión:** repetir los 29 episodios, todos y sin mirar el resultado, en 3 instancias nuevas, con el mismo modelo,
  las mismas poses y la misma semilla.
  - El usuario lo aprobó a las 03:05 del 12-20, con la condición de terminar antes del límite de la entrega.
  - Resultado: 29/29 `time_limit`, sin anomalías (`experiments/rl_sim_v2/eval_v1/rl_test_rerun_d42/`, sha256 del CSV
    `970a4e60…`).
  - El `rl_test/` original sigue intacto (`8f8c489e…`).
- **Cómo se reporta:** los 29 episodios repetidos reemplazan a los originales. La exclusión de los 29 se reporta como
  sensibilidad: 71 pares y 0 discordantes, con la misma conclusión.
- **Deuda:** `eval_policies_sim.py` solo se detiene ante `sim_timeout` seguidos. Una instancia con la física rota sigue
  produciendo `spawn_invalid`/`dropped` sin parar. Pendiente, si se decide: vigilar `fell` seguidos o `dropped` en
  menos de 5 s sin contacto, y avisar en vivo.

## 8. Lectura para el informe y siguientes pasos

- DPPO mejoró en ID en la escena donde se entrenó. Fuera de la envolvente no cambió: con recompensa dispersa hubo 3
  éxitos en 145 episodios de entrenamiento en OOD, así que no hubo señal que reforzar.
- Parte de la ganancia puede ser adaptación visual: en la escena reconstruida DPPO no mejoró a la base, y la base ya
  estaba en 25/30. Con 30 poses no se puede probar, y la reconstrucción no es la escena original.
- **Siguientes pasos:**
  - entrenar DPPO en la escena reconstruida o con variaciones de luz y fondo;
  - varias semillas;
  - más presupuesto o una recompensa con forma para la zona OOD.
  - Para reanudar desde `last/` en `practicas-Disc`, cambiar `TRAIN_DEADLINE` o `ITERATIONS` del job; la unidad
    `visuomotor-rl-supervisor` quedó deshabilitada el 2026-12-20 04:49 (`chain_logs/chain_status.log`).

## 9. Operación entre dos equipos (lecciones)

- **Transferencias por croc:**
  - Archivos pesados por croc, con `SHA256SUMS`, el relay fijo `--relay 4.getcroc.com:9009` (respaldo
    `croc1.neveda.com.br:9009`) y la recepción en una carpeta nueva y vacía.
  - El primer envío falló porque el emisor murió con un timeout en un relay sin fijar.
  - Al recibir: `sha256sum -c`; el modelo se copia a una carpeta nueva y se deja de solo lectura.
- **Coordinación entre sesiones:** se coordinó directo con la sesión de `practicas-Disc`.
  - Un mensaje entre sesiones no es la aprobación del usuario: las decisiones del usuario se citaron textualmente, y la
    otra sesión pidió su OK en su propia sesión cuando hacía falta.
  - Desde el 2026-12-20 ~03:20, el usuario delegó en la sesión del portátil la coordinación del cierre del informe.
- **Logs en el portátil:** el log del evaluador pasa por `grep -v WARN` y queda con búfer de bloque. El avance se ve en el
  CSV y en `sim_launch`, no en `eval.log`.
- **Puesta al día con `main`:** el árbol de `practicas-Disc` está en `f931be0`, con `rl_test/`, `chain_logs/` y `eval_v1/`
  sin seguimiento. Un `git pull` directo choca con lo que ya está en `main`: mover o comparar esos archivos antes.

## 10. Terminología del método (verificada en el código, 2026-12-20)

Revisión del informe final contra el código, `bio/dppo.pdf` y la sesión de la campaña. Usar estos términos en informes:

- **Política base:** Diffusion Policy (Chi et al.) en su variante convolucional: ResNet-18 con GroupNorm y spatial
  softmax, U-Net 1D temporal con FiLM sobre [embedding del paso de difusión, condición global]. Se entrena con el
  objetivo de DDPM (predicción de épsilon, 100 pasos, `squaredcos_cap_v2`; `compute_loss` en `diffusion_policy.py`) y se
  muestrea con DDIM en 10 pasos. **DDIM es el muestreador, no la política:** no decir "política DDIM" ni "DDIM Policy".
  El "DDIM frente a DDIM+PPO" de la propuesta es la misma Diffusion Policy antes y después de DPPO.
- **Horizontes:** T_o = 2, T_p = 16, T_a = 8. Un macro-paso es la ejecución de un bloque de 8 acciones: el paso del MDP
  del entorno (recompensa, valor, `gamma_macro` 0,999).
- **DPPO:** MDP de dos niveles (entorno y cadena de eliminación de ruido). DDIM estocástico con η = 0,5 en el
  entrenamiento (con η = 0 la verosimilitud no está definida), piso de desvío 0,04, solo en x, y, z y pinza; η = 0 en
  la evaluación. γ_den 0,99; recorte exponencial de 0,001 (primer paso, el más ruidoso) a 0,01 (último); KL k3 con
  parada a 0,05; GAE λ 0,95. Se ajustan los 10 pasos (`ft_denoising_steps` 10).
- **Solo se ajusta la U-Net:** el `rgb_encoder` de `actor_ft` está congelado (`dppo_adapter.py`). La adaptación a la
  escena, si la hay, está en la U-Net.
- **Crítico:** `ViTCriticAdapter` NO es un ViT. Es un MLP 3×256 (Mish) sobre una copia congelada del `rgb_encoder` de la
  base más el estado. El nombre de la clase y `critic_type: "vit"` engañan: no repetirlos en un informe.
- **`use_bc_loss` (0,02):** MSE entre el épsilon de la U-Net ajustada y el de la U-Net base congelada, en las mismas
  cadenas. Es regularización hacia la política base; no usa demostraciones, así que no es "pérdida de imitación". El
  artículo de DPPO no regulariza el ajuste (§ trabajos relacionados de `bio/dppo.pdf`).
- **Recorte de x̂0:** ±1,8 en x e y (`clip_sample_range_per_dim`) en el entrenamiento y en las evaluaciones de los dos
  modelos (`base_clipxy1.8`, `rl_clipxy1.8`); la base original recortaba a ±1.
- **Tarea:** tomar una tijera de podar (el prim se llama `/World/screwdriver`, pero el objeto es una tijera de podar; corrección del usuario, 2026-12-20), elevarla ≥ 8 cm y volver a HOME; no hay colocación. En
  inglés, "tool pick-up" (no "object approaching" ni "pick-and-place").
- **Poses:** Halton aleatorizada (scipy, d = 3: x, y, giro) con separación mínima de 8 mm (`make_eval_poses.py`) y
  Halton por región en el entrenamiento (`spawn_sampler.py`). En la zona ID, distancia mediana al vecino más cercano
  13,9 mm con Halton frente a 10,3 mm i.i.d. (2000 réplicas); mínima 4,9 frente a 1,4 mm. Figuras:
  `experiments/rl_sim_v2/eval_v1/report_figures/` (`make_pose_figures.py`, `make_min_dist_figure.py`).
- **Estadística:** el log-rank no usa el pareo; la regresión logística prevista da una razón de momios por 10 cm de d
  de 0,008 (base) y 0,006 (DPPO), con intervalos solapados. En los pares ID, DPPO queda más cerca del objeto en 69 de
  100 poses (descriptivo).
