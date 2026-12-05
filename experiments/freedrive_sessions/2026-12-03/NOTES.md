# Free-Drive con el xArm5: primera prueba en el brazo (2026-12-03)

Sin recolector ni cámara: puente real desarmado con `free_drive_enabled:=true`, `gripper_type:=none`, latido manual con
`tools/xarm5/freedrive/fd_probe.py`. Código en la Jetson: `794eb82` (imagen reconstruida ese día). Guía por voz desde el
PC y el usuario junto al brazo con la parada de emergencia. Muestras crudas de `/xarm/robot_states` en `probe/*.csv`.

## Preparación

- Carga **estimada**, no pesada (decisión del usuario): 0,15 kg, centro de masa [40, −10, 20] mm desde la brida.
- Frenos: el usuario los liberó desde RViz («Release brakes») y lo confirmó. El puente reportó `mt_brake=0b11111` y
  `mt_able=0b11111`.
- La compilación de la imagen falló la primera vez porque la red del laboratorio no tiene internet: pip intentaba bajar
  setuptools para el aislamiento. Arreglado en `d70138b` (`--no-build-isolation`; la imagen ya trae setuptools 68).

## Resultados

| Prueba | Resultado | Criterio | Veredicto |
|---|---|---|---|
| P3 deriva en HOME3, sin tocar | 0,003 mm y 0,00° en 18,9 s en modo 2 | < 5 mm y < 1° en 10 s | aprobada |
| P3 deriva en pose baja extendida, TCP (0,58, −0,05, 0,27) m | 0,0 mm y 0,00° en 19,4 s | ídem | aprobada |
| Mover a mano, de HOME3 a la pose baja | 63 s en modo 2, sin errores; TCP p95 56 mm/s, máx 129 mm/s; J2 70,6° y J4 52,6° de rango | sin C37 | aprobada |
| P6 salto al salir (`free_drive_off`) | 0,00 mm en los 8,9 s siguientes | < 2 mm | aprobada (1 de 3 paradas) |
| P4 latido cortado | `free_drive_active=False` a 0,81 s; robot fuera del modo 2 a 0,83 s | ≤ 1,5 s | aprobada |
| Salida por latido al final de la primera deriva | `heartbeat_lost_(>_1.0_s)`, el brazo quedó sostenido | — | correcto |

## Incidente: C37 al entrar con el brazo agarrado

- **Qué pasó:**
  - en el primer intento de mover a mano, la voz pidió tomar el brazo ANTES de entrar al modo libre;
  - el robot pasó a modo 2 y, a los ~80 ms, el controlador marcó C37 («Abnormal Motion in Manual Mode»), con 0,7 mm de
    desplazamiento en 60 ms, y volvió a modo 0;
  - `free_drive_on` ya había respondido éxito, porque vio el modo 2;
  - el usuario empujó un brazo sostenido en posición («no puedo moverlo, está duro»).
- **Recuperación:** `~/brakes_off` (hace `clean_error`, sostiene el brazo, verifica los frenos). Quedó `err=0` y el brazo
  quieto.
- **Regla nueva:** **entrar al modo libre con las manos FUERA del brazo**. Tomarlo solo después de confirmar el modo 2
  (la voz dice «ahora puede tomarlo»). Con esa regla, el segundo intento duró 63 s sin errores.
- **Causa:** el manual (Developer Manual v2.0.1, C37) culpa a la carga o a la instalación configuradas. Como sin manos no
  hubo error ni deriva, aquí la causa fue la fuerza de la mano al soltarse.

## Lecturas y pendientes

- **La deriva es exactamente 0:** en modo 2, el brazo sin empujar se queda quieto, por rozamiento o zona muerta del
  controlador. P3 confirma que no hay deriva, pero no mide bien qué tan buena es la carga estimada. Los 63 s de
  movimiento sin C37 sugieren que la estimación alcanza; pesarla sigue siendo lo correcto.
- **Pendiente con la cámara** (ya conectada al final de la sesión): P5 (duración máxima), P6 con 3 paradas, P7 (desfase)
  y P8 (tres demos hasta LISTO), con el recolector.
- **Pendiente en el software:**
  - confirmación de frenos en el recolector (voz, más RViz «Release/Engage brakes», más la tecla de confirmación);
  - aviso de manos fuera al entrar;
  - que `free_drive_on` no informe éxito si el modo 2 se cae justo después.
- **TCP offset del controlador en 0:** no se verificó en UFACTORY Studio.
- **Montaje de la cámara:** el usuario la montó y conectó ese día. Si el soporte no es el mismo que el de la
  calibración del 2026-11-24, hay que volver a medir la extrínseca (comandos 32–35) antes de recolectar datos
  definitivos.

## Piloto con el recolector (tarde) — NO VÁLIDO

- **Tres episodios** grabados en `demonstrations_freedrive_pilot` (`episode_0000-0002`, en la Jetson). El usuario pidió
  no usarlos: en Free-Drive, **la J5 (el giro del TCP) no se libera**. No se borran porque son crudos; quedan fuera de
  todo armado.
- **Medido:**
  - en los 3 episodios, J5 tiene un rango de 0,0°, mientras J2 y J4 recorren 50–75°;
  - en `probe/fd_move2.csv` (63 s en modo 2), J5 toma solo 2 valores distintos (0,0003°), frente a cientos en las
    demás juntas.

  Eso es una junta **sostenida**, no rozamiento.
- **Hipótesis, por orden:**
  1. el controlador o el firmware no liberan J5 en el modo de enseñanza articular;
  2. la sensibilidad de enseñanza es baja. El puente no la fija (`free_drive_teach_sensitivity: 0`); el valor por
     defecto de UFACTORY es 3, y el rango, 1–5.

  Los documentos de UFACTORY no mencionan bloqueos por junta en el modo manual.
- **Próximas pruebas:**
  1. el usuario, en UFACTORY Studio y con el puente apagado: ¿J5 gira en «Manual Mode»?;
  2. `set_teach_sensitivity` 5 y Free-Drive girando solo la muñeca;
  3. anotar la versión de firmware.
- **C37:** el SDK tiene `set_mode(2, detection_param)` (0 = detección de movimiento encendida, 1 = apagada; firmware
  ≥ 1.10.1). Esa detección es la que da C37. El servicio `set_mode` de `xarm_ros2` no pasa ese parámetro.
## Diagnóstico de J5 (noche): la causa es la sensibilidad de enseñanza

- **Montaje:**
  - puente real desarmado, `free_drive_enabled:=true` y `gripper_type:=none`, sin cámara;
  - código de la imagen: `8ef0806`;
  - firmware del controlador **v2.5.1** (`DETAIL: 5,5,XF1305,DC1305,v2.5.1`) y SDK 1.18.2.
- **Al levantar el puente:** primero falló porque `eth0` de la Jetson no tenía enlace (carrier 0) y el driver murió con «Tcp control connection failed». Con el controlador encendido, el enlace subió solo (perfil fijo 192.168.1.5/24).
- **`tools/xarm5/freedrive/fd_j5_test.sh --sens "3 5" --seconds 25 --yes`**, dos rondas a pedido del usuario. Brazo en HOME3, frenos 0b11111 y err 0 al empezar y al terminar. El usuario giró solo la muñeca.

| Ronda | Sensibilidad 3 | Sensibilidad 5 |
|---|---|---|
| 1 | J5 0,0° (bloqueada; las otras juntas, 0,0°) | J5 64,9° (−26,7 a 38,2°) |
| 2 | J5 0,0° (bloqueada) | J5 84,5° (−44,8 a 39,7°) |

- **CSV:** `probe/fd_j5_sens{3,5}_run{1,2}.csv`.
- **Cómo se movió J5 con la sensibilidad 5:** en 4–6 tramos continuos, a 22–25°/s típicos y 60°/s como máximo, sin trabas aparentes. El usuario: «se mueve pero está un poco duro». La 5 es el máximo del controlador.
- **Conclusión:** J5 se libera con la sensibilidad 5 y no con la 3. El puente no la fija (`free_drive_teach_sensitivity: 0`), y el controlador quedó en 5 al terminar.
- **Pendiente:**
  1. fijar `free_drive_teach_sensitivity: 5` en `xarm5_real_params.yaml` (espera el OK del usuario) y reconstruir la imagen de la Jetson;
  2. repetir la deriva P3 con la sensibilidad 5 antes de recolectar;
  3. opcional, para que se sienta más liviano: identificar la fricción de las juntas (`iden_joint_friction`) y la carga (`iden_tcp_load`). Las dos mueven el brazo solas: necesitan el OK del usuario y el puente apagado, mejor desde UFACTORY Studio. Comparar antes y después con esta misma prueba.
- **Técnica:** girar desde la placa de la brida, nunca desde el soporte de la cámara (invalida la calibración).

## Otros arreglos de la sesión

- El reloj de la Jetson estaba en 1970 (sin internet ni NTP): se puso con `sudo date` y `hwclock -w` desde el PC. A la noche
  conservaba la hora.
- El recolector no arrancaba en tmux porque el shell del usuario convierte `ssh` en el ssh de kitty: ahora es
  `command ssh` en `fd_session.sh`.
- Cámara en la Jetson: color a 29,9 Hz y profundidad alineada a ~29 Hz.
