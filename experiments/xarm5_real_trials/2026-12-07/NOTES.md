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

## Siguiente (pedido del usuario)

1. Más reactividad: ajustar el suavizador de pose y la ventana de acciones ejecutadas por inferencia DDIM (y revisar el
   tope de velocidad del puente).
2. Parámetro en `policy_node`: que el done detenga el episodio (como hoy) o un bucle libre que siga infiriendo y
   publique el done sin detenerse.
