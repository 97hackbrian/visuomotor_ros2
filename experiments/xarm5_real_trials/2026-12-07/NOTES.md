# Ensayos en el xArm5 real, 2026-12-07: T1 e35 (R1, sin estado) y T3 e35 (R2, dropout de z)

Complementa `summary.md` y `trials.csv`, que genera `tools/xarm5/real_trial_metrics.py` tras cada intento. Aquí van
el montaje, los juicios manuales y la lectura. **Resultado preliminar:** los dos modelos entrenados con el dataset único
v8 + v9 + Free-Drive funcionaron en los 8 intentos y pararon a la altura de la herramienta.

## Montaje

- **Jetson:**
  - repo llevado de `85360f7` a `cdd255c` con `git bundle` (`~/v8_staging/dec07.bundle`);
  - imagen reconstruida en 73 s (`visuomotor_jetson:realsense`, `8da8e40a91f1`). Respaldo de la anterior:
    `visuomotor_jetson:realsense-pre-2026-12-07` (`66e41793e421`). Log en `jetson_logs/image_build_2026-12-07.log`;
  - contenedor recreado con `docker-compose.yml` + `.realsense.yml` + `.freedrive.yml` (los mismos con que corría).
    Eso cortó el puente del usuario (`free_drive_enabled:=true`); lo relanzó el agente con `lab.sh stack`;
  - el reloj del contenedor sigue en 1970 (sin internet): los sellos de los logs de la Jetson no son la hora real.
- **Modelos**, subidos con `lab.sh model-push` y verificados por sha256:
  - T1 e35 = `visuomotor_core/outputs/train_real_v8v9fd_R1_relative_ee_e150/checkpoints/epoch_35`
    (`cecba9b0…`), en `/tmp/vtrials/models/T1_e35`;
  - T3 e35 = `visuomotor_core/outputs/train_real_v8v9fd_R2_relative_ee_e180/checkpoints/epoch_35`
    (`925d7b41…`), en `/tmp/vtrials/models/T3_e35`;
  - viven en `/tmp` del contenedor: se pierden si se recrea.
- **Latencia en la Jetson** (`benchmark_jetson.py`, 5 pasos DDIM, 50 iteraciones): T1 71,4 ± 0,9 ms y T3
  72,3 ± 3,0 ms con CUDA Graph (sin grafo: 116 y 121 ms). Igual que e125 (69 ms).
- **Servidor de política:** arranque de 18,0 s (T1) y 21,7 s (T3), con CUDA Graph de ~6,2 s.
- **Puente:** sin pinza (`gripper_type:=none`), a 5 cm/s, un solo proceso. Auto-stop 0,60 × 5, vigilante 45 s y piso 0,15 m.
- **Vista de HOME3** (`views/home3_114204.png`): coincide con la referencia (mesa, dos ArUco y base amarilla abajo).
- **Ensayos en seco** (`dry_run_114423` T1, `dry_run_114633` T3): con el brazo quieto, el comando avanza ~2,5 cm hacia
  la herramienta a altura constante (T3 baja 3 mm) y el done queda en ≤ 0,004.

## Resultados (modo libre: el usuario elige la posición y mueve la herramienta durante la aproximación)

Éxito = parada automática sobre la herramienta, sin intervención y sin rechazos del puente. Juicio del usuario: los 8
intentos fueron exitosos y buenos.

| Intento | Modelo | Herramienta | Parada (s) | done | TCP final (m) | Lectura |
|---|---|---|---|---|---|---|
| 1 | T3 e35 | mesa, c5 0 | 15,7 | 0,80 | (0,507, −0,056, 0,426) | centrada, encuadre de las demos (escala 0,96) |
| 2 | T3 e35 | en la mano, en alto | 23,2 | 0,69 | (0,465, −0,049, 0,562) | paró a la altura de la herramienta, más cerca que en las demos (escala 2,2) |
| 3 | T3 e35 | en la mano, arriba a la izquierda | 13,3 | 0,66 | (0,330, −0,031, 0,682) | paró arriba, a su altura; quedó descentrada a la izquierda de la imagen |
| 4 | T3 e35 | en la mano, llevada hasta la cámara | 4,1 | 0,998 | (0,229, −0,020, 0,693) | paró al tenerla encima |
| 5 | T1 e35 | mesa, izquierda lejos | 25,5 | 0,99 | (0,557, 0,222, 0,463) | +22 cm en y, centrada, encuadre de las demos (escala 0,82); la métrica automática da falso negativo |
| 6 | T1 e35 | en la mano, lejos y en alto | 17,3 | 0,998 | (0,510, −0,035, 0,569) | casi pegada a la cámara (escala 3,8) |
| 7 | T1 e35 | sin herramienta al inicio; presentada por la izquierda | 11,4 | 0,998 | (0,303, 0,145, 0,615) | avanzó con la mesa vacía y paró con la herramienta pegada a la cámara |
| 8 | T1 e35 | mesa, borde izquierdo (casi fuera de la imagen) | 20,9 | 0,82 | (0,489, 0,183, 0,442) | centrada, encuadre de las demos (escala 0,97) |

- **Total: 8/8** paradas automáticas sobre la herramienta (IC de Wilson al 95 %: 68–100 %); 4/4 por modelo (51–100 %).
- 0 rechazos del puente y 0 paradas por el piso o por tiempo.
- Primera acción a 0,62–0,74 s del inicio del episodio; RESET adaptativo de 0,55 s (en HOME).
- Velocidad p95 de 50–54 mm/s: el tope de 5 cm/s del puente.

## Lectura

- **Altura:** el usuario probó la herramienta a distintas alturas y los dos modelos pararon a la que correspondía (TCP
  final entre 0,43 y 0,69 m). Es lo que fallaba e125 con la herramienta elevada (no paraba en 7 de las 20 demos v9 en la
  reproducción).
- **Seguimiento:** corrigen la posición en xy y la orientación cuando la herramienta se mueve, pero reaccionan lento
  (observación del usuario). El brazo va a 5 cm/s (tope del puente) y el comando pasa por el suavizador de pose.
- **Con la herramienta en la mano** paran más cerca que en las demos (escala 1,4–4). Las demos siempre tienen la
  herramienta sobre una superficie.
- **Sin comparación todavía entre T1 y T3:** las posiciones fueron libres y distintas. Hace falta el mismo lugar con los
  dos modelos y la herramienta quieta.
- `real_trial_metrics.py` usa como referencia de la vista final las demos de v7: no sirve como criterio estricto para
  estos modelos. Vale el juicio manual sobre `final.png`.

## Pedido del usuario tras los intentos 1–8

1. Más reactividad: ajustar el suavizador de pose y la ventana de acciones ejecutadas por inferencia DDIM (y revisar el
   tope de velocidad del puente).
2. Parámetro en `policy_node`: que el done detenga el episodio (como hoy) o un bucle libre que siga infiriendo y
   publique el done sin detenerse.

Implementado en `951c115` (velocidad del puente por argumento con techo duro, `TE_K`, `N_ACTION_STEPS`, `DONE_MODE`,
parada suave y `run_config.json` por intento) y desplegado en la Jetson (imagen reconstruida). Todo lo que sigue es T3 e35.

## Reactividad (intentos 9–11, parada por el done)

| Intento | Puente | `te_k` / `n_action_steps` | Parada (s) | p95 (mm/s) | Lectura |
|---|---|---|---|---|---|
| 9 | 5 cm/s | 0,1 / 2 | 40,5 | 45 | más lento que 1–8 |
| 10 | 8 cm/s | 0,1 / 2 | 34,8 | 37 | sigue lento: no lo limita el puente |
| 11 | 8 cm/s | 0 / 3 (YAML) | 28,1 | 75 | el usuario lo notó más reactivo |

- `te_k` > 0 o `n_action_steps` 2 reducen el adelanto del comando sobre la pose medida (~2 mm): el brazo va más lento.
- La política imita el ritmo de las demos (mediana 42 mm/s en movimiento, IQR 36–47, p90 68). A 8 cm/s el puente ya
  no limita, y el filtro One-Euro (1,5 / 0,007) no es el cuello de botella.
- Queda: política original (`te_k` 0, `n` 3) con el puente a 8 cm/s.

## Modo libre (intentos 12–21: `DONE_MODE=free`, puente a 8 cm/s)

- `policy_node` con `enable_neural_auto_stop: false`: sigue infiriendo y publica el done; el vigilante registra cuándo
  superó 0,60 × 5 (`done_cross_s`). Cada intento lo terminó el usuario con la tecla S de una sesión tmux.
- Herramienta libre, en la mesa o en la mano (las etiquetas quedaron todas iguales: «P4 … modo libre»).

| Intento | Duración (s) | Cruce del done (s) | z mínima (m) | Recorrido (mm) | Recortes del puente |
|---|---|---|---|---|---|
| 12 | 60,7 | 6,9 | 0,335 | 902 | 0 |
| 13 | 62,0 | 24,9 | 0,339 | 785 | 0 |
| 14 | 77,8 | 31,8 | 0,224 | 981 | 2 |
| 15 | 37,0 | 15,3 | 0,643 | 480 | 0 |
| 16 | 47,0 | 26,8 | 0,242 | 833 | 1 |
| 17 | 41,4 | 23,4 | 0,229 | 797 | 1 |
| 18 | 39,5 | 19,8 | 0,292 | 856 | 8 |
| 19 | 28,7 | — | 0,255 | 824 | 8 |
| 20 | 29,5 | 23,7 | 0,282 | 604 | 0 |
| 21 | 37,3 | 37,2 | 0,270 | 768 | 1 |

- El done cruzó 0,60 × 5 en **9/10** (IC de Wilson al 95 %: 60–98 %), con mediana de 23,7 s. Lejos de la herramienta
  queda en 0 (0–10 % de las inferencias con el TCP > 15 cm por encima de su altura final).
- **El 19 no cruzó** (máximo 0,006). La herramienta estaba al fondo de la mesa, en el borde del alcance (x = 0,69 m), y
  el puente recortó 8 comandos: el brazo no llegó a la distancia de las demos.
- **Después del done, la política sigue bajando despacio.** En 16, 17, 19 y 21 terminó 3–6 cm por debajo de donde el done
  se encendió, y el done se apagó al quedar la cámara más cerca que en las demos (16: 58 % a z ≈ 0,33 m, 0 % a 0,28 m).
  El done responde a «a la distancia de las demos», no a «ya llegó». En modo libre, el usuario tiene que detenerlo; la
  parada por el done es lo que sostiene la pose.
- Los recortes del puente son clamps, no rechazos: el primer comando pide z = 0,750 (HOME3, en el techo de la caja), y los
  de 18 y 19 son el borde del alcance (y = −0,31 m; x = 0,69 m).
- 0 paradas por el piso (z mínima 0,224 m) y 0 por tiempo.

## Herramientas que salieron de esta sesión

- `tools/xarm5/real_trials/trial_tmux.sh` (`up`/`run`/`wait`/`status`/`down`) y `stop_key.sh`. Todos los intentos se
  lanzan en una sesión tmux visible, con la tecla S para la parada suave. Pedido del usuario.
- `real_trial_metrics.py`:
  - cuenta aparte los intentos de modo libre (`free_mode`, `done_reached`);
  - toma el modelo de `run_config.json`;
  - sesiones viejas: salida idéntica byte a byte.
- `plot_real_trial.py`: el límite del puente en la gráfica sale de `run_config.json` (antes decía siempre 5 cm/s).
- Skill `xarm5-real-robot-trials` v0.3, con los argumentos `placement=grid|free`, `done_mode=stop|free`, `speed`,
  `te_k`, `n_action_steps` y `smoother`.

## Herramienta libre y modo libre, segunda tanda (intentos 22–42, 14:46–15:55)

- **Configuración:** igual que en los intentos 12–21: `DONE_MODE=free`, puente a 8 cm/s, `te_k` 0 y `n` 3, y siempre
  en tmux (`trial_tmux.sh`, tecla S).
  - El usuario apagó y volvió a encender la Jetson. Su puente (5 cm/s, `free_drive_enabled`) se detuvo con su OK y se
    relanzó a 8 cm/s.
  - T1 e35 se volvió a subir con `model-push`, porque se había perdido.
- **Modelos:** T3 e35 en los intentos 22–24 y 30–42; T1 e35 en los intentos 25–29.

| Intento | Modelo | Escena (de `pre.png`) | Fin | Cruce del done (s) | Máx. done | z mín. (m) | Recortes | Lectura |
|---|---|---|---|---|---|---|---|---|
| 22 | T3 | mesa centro | S 70 s | 15,2 | 1,00 | 0,21 | 0 | done encendido a z 0,33–0,38; después siguió bajando y derivó a la derecha |
| 23 | T3 | herramienta en la mano, a la derecha (etiqueta «mesa») | 90 s | 7,3 | 1,00 | 0,27 | 8 | siguió la mano alta (z ≈ 0,73, techo de la caja) |
| 24 | T3 | en la mano y después sobre la mesa | 90 s | 15,3 | 1,00 | 0,30 | 3 | done con el brazo alto; volvió a subir sobre la mesa |
| 25 | T1 | en la mano / movida | S 41 s | 19,8 | 1,00 | 0,26 | 0 | igual que T3: siguió bajando y el done se apagó |
| 26 | T1 | en la mano / movida | S 37 s | — | 0,06 | 0,23 | 6 | borde del alcance (x 0,70) |
| 27 | T1 | en la mano / movida | S 39 s | — | 0,595 | 0,37 | 0 | quedó justo bajo el umbral |
| 28 | T1 | mesa lejos, hojas a ~180° | S 45 s | — | 0,01 | 0,21 | 0 | llegó encima; el done no subió |
| 29 | T1 | mesa, junto a la base | S 24 s | — | 0,19 | 0,26 | 0 | perdió la herramienta de vista |
| 30 | T3 | mesa, junto a la base (el usuario con una regla) | S 35 s | 29,3 | 0,79 | **0,162** | 0 | la encontró, pero llegó a 1,2 cm del piso del vigilante |
| 31 | T3 | mantel doblado: herramienta sobre la madera | S 48 s | 20,3 | 0,80 | 0,29 | 0 | llegó; done débil (< 10 % de las inferencias) |
| 32 | T3 | mantel doblado; herramienta en la mano | 90 s | 30,3 | 1,00 | 0,27 | 0 | **el mejor:** done encendido 60 s seguidos (61–100 %), sostenido sobre la herramienta (z 0,31 → 0,28) |
| 33 | T3 | 2 tijeras + caja naranja | S 55 s | — | 0,18 | 0,27 | 8 | fue a la tijera del fondo; borde del alcance |
| 34 | T3 | 2 tijeras + caja naranja al fondo | S 70 s | 27,0 | 1,00 | 0,34 | 8 | **fue a la caja naranja** y el done la tomó como meta (100 % a 50–60 s) |
| 35 | T3 | caja naranja al frente + 2 tijeras | S 31 s | — | 0,19 | 0,63 | 5 | no eligió: quedó alto y giró la muñeca ~90° |
| 36 | T3 | 2 tijeras (sin caja) | S 15 s | — | 0,01 | 0,44 | 0 | fue a la izquierda; cortado a media aproximación |
| 37 | T3 | 2 tijeras | S 29 s | — | 0,40 | 0,25 | 0 | llegó a la izquierda, muy cerca; el done no cruzó |
| 38 | T3 | 2 tijeras rojas | S 34 s | — | 0,20 | 0,27 | 0 | llegó a la derecha, centrada; el done no cruzó |
| 39 | T3 | tijera + pinzas azules y amarillas | S 29 s | — | 0,01 | 0,27 | 6 | eligió la tijera; el done no subió |
| 40 | T3 | tijera + pinzas azules y amarillas | S 28 s | 21,9 | 0,80 | 0,24 | 0 | eligió la tijera; el done cruzó |
| 41 | T3 | tijera encimada con las pinzas amarillas | S 39 s | 33,1 | 1,00 | 0,25 | 0 | eligió la tijera; el done cruzó |
| 42 | T3 | una tijera en la mano y otra en la mesa, lejos, + pinzas | S 38 s | — | 0,01 | 0,35 | 8 | fue a la de la mesa (x 0,65), borde del alcance |

**Balance:**
- **Modo libre en la sesión (12–42; `summary.md`):** el done superó 0,60 × 5 en 19 de 31 intentos (IC 44–76 %), con
  una mediana de 23,4 s hasta el cruce.
  - T3: 18 de 26.
  - T1: 1 de 5 (en la mañana, con parada por el done, había parado 4/4).
- **Elección del objetivo con distractores:**
  - El modelo no confunde la tijera con pinzas de otro color (39–41, 3/3 eligieron la tijera).
  - Con otro objeto naranja grande sí se confunde: en el 34 fue a la caja y el done la aceptó; en el 35 no eligió.
  - Entre dos tijeras elige una sin dudar (36–38).
  - Lectura: la política se guía en buena medida por el color naranja-rojo. Las demos tienen una sola herramienta.
- **Fallas del done, con la cámara sobre la herramienta (28, 37, 38, 39):**
  - el done no subió, o subió por debajo del umbral;
  - en las demás fallas, el brazo terminó en el borde del alcance (26, 33, 42: x ≈ 0,65–0,70 y recortes del puente).
  - Bajar rápido (p95 73–81 mm/s) parece pasar de largo la distancia de las demos: la ventana del done es corta.
    Está por verificar.
- **Escena:** con el mantel doblado (31, 32) la aproximación funcionó; el 32 fue el mejor de la sesión.
- **Seguridad:**
  - El intento 30 bajó a z = 0,162 m, junto a la base. El piso de 0,15 m es necesario.
  - El 23 y el 24 rozaron el techo de la caja (z 0,75) siguiendo la mano.

**Por hacer en la próxima sesión** (pedido del usuario: más pruebas de los modelos en el robot, otro día):
- comparar T1 y T3 con la herramienta en las mismas posiciones fijas (`placement=grid`, `done_mode=stop`);
- etiquetar cada intento con la escena real; en 23 y 24 la etiqueta «mesa» no coincide con `pre.png`.
