# Grabador rápido de demostraciones en simulación (2026-12-30)

**Pregunta:** ¿se pueden grabar demostraciones mucho más rápido que el tiempo real y que el archivo quede como si el tiempo pasara normal?
Pedido del usuario. **Sí.** Uso: `tools/sim/celda_xarm5/README.md`, «Grabar demostraciones».

## Resultado

| | Con el driver y ROS (`run_experts.py`) | Grabador, 1 simulador | Grabador, 2 simuladores |
|---|---|---|---|
| Reloj por demostración | 20 s | 9–10 s | 11 s cada uno |
| Demostraciones por hora | 180 | 373 | **615** |

Portátil (RTX 4060, 31 GB). Una demostración dura unos 10,8 s de simulación. Con dos simuladores usa 17 GB de RAM; con tres, 23 GB: queda descartado,
porque ya hubo cierres de sesión por falta de memoria.

- **El tiempo queda exacto.** En 39 demostraciones, todas las imágenes están a 0,0500 s de la anterior y el brazo se registra cada 8,33 ms.
- **El movimiento es el de la cadena real.** Cinco recorridos repetidos con el driver y el puente (`comparar_con_cadena_real.py`): 0,33 mm de mediana, 2,2 mm
  en el p95 y 3,8 mm en el peor instante. La posición final difiere 0,01–0,04 mm.
- **Imagen y brazo están sincronizados.** Reproyectando el ArUco 12 (`sincronia.py`), el mejor desfase es 0 ± 5 ms, con 0,3–0,7 px de error.
  (Una demostración dio 2 px, también en 0 ± 5 ms: el ArUco estaba tapado en parte.)
- **Ensayo de 40** (tijera provisoria, `auto`, 30 % con la mesa elevada; `ensayo_40.json`): 39 quedaron sujetas. La otra se soltó al levantarla y no se
  guardó; se repite igual en esa posición y sale bien en otra, así que el grabador reintenta en otro lugar.

## Qué se encontró en el camino

1. **Imágenes perdidas.** Preguntar por «la última imagen» perdía hasta 1 de cada 10 cuando el proceso estaba cargado: dos terminaban en el mismo ciclo y una
   pisaba a la otra. Ahora la cámara las entrega en una cola (`camera_node.py`), y con la misma carga no falta ninguna (301 seguidas). También vale para el modo con ROS.
2. **Comprimir dentro del simulador lo frenaba.** Se guarda desde otro proceso (`demo_writer.py`).
3. **En qué se va el tiempo** (32 ms por cuadro, un simulador): dibujar ~14, Python en cada paso de física ~10, cámara ~4,5, física ~4. La GPU queda
   ociosa la mitad del tiempo, por eso conviene más un segundo simulador que pulir milisegundos.
4. **Alcance.** Con la mesa elevada, algunas posiciones quedan fuera del alcance del brazo (a 69 cm faltaba 1 cm). El grabador lo comprueba antes y sortea otra.

## En el escritorio (RTX 4090, i9-13900K con topes de potencia y perfil power-saver, 62 GB)

20 demostraciones de prueba con cada cantidad de simuladores (tijera provisoria, `--elevada 0.3`), 2026-12-30. Ninguna imagen faltó; los permisos de
la carpeta de paso funcionaron igual en Docker rootless.

| Simuladores | Cada uno (veces el tiempo real) | Demostraciones por hora, los N juntos | 20 de punta a punta | RAM del equipo | GPU |
|---|---|---|---|---|---|
| 2 | 1,08 y 0,57 | ~410 | 7,4 min | 24,3 GB (+19,5) | 3,3 GB, 4 % de uso |
| 3 | 0,98, 1,00 y 0,58 | ~640 | 6 min | 28,9 GB (+24,2) | 5,8 GB, 5 % de uso |

- Manda la CPU, no la GPU. En estas dos tandas uno de los simuladores fue a la mitad (probablemente en los núcleos de eficiencia) y, con el reparto
  fijo de entonces, marcaba el final.
- **Reparto por turnos (desde `deda118`):** cada simulador toma la siguiente demostración libre. 12 demostraciones con 3 simuladores: 2 min 14 s de punta a
  punta, sin reintentos ni imágenes faltantes; hicieron 5, 4 y 3, a 0,71, 0,67 y 0,62 veces el tiempo real, ~530 por hora entre los tres.
- La velocidad cambia de una tanda a otra: con 3 simuladores, contar con 530–640 por hora, más el arranque.

## Geometría auxiliar (T7) con datos simulados

`build_geometry_targets.py --from-dataset` acepta `pose_source: sim_joints` (`source_policies` en `geometry_targets_params.yaml`):

- **Profundidad, mesa y vertical:** escala de profundidad del atributo del episodio (`depth_scale`, 1,0, no 0,986) y altura exacta de la mesa (`table_z_m`,
  que ahora escribe `build_sim_dataset.py`: 0,020 m más la elevación). Vertical exacta. Tolerancia exigida: 3 mm y 0,5°. En las 20 demos el plano quedó a
  −0,23 mm de mediana (peor 0,35 mm) y la normal a 0,015° (peor 0,09°).
- **La garra fuera de la nube:** se quitan los puntos a menos de 3 mm de su superficie, con las mallas y la cinemática del paquete oficial
  `xarm_description` (`tools/xarm5/gripper_model.py`), la apertura de cada cuadro y la base del gripper en el marco óptico (`T_opt_gripper_base`, que
  escribe `build_sim_dataset.py`).
  - **El modelo encaja:** proyectado en la imagen, cae a 1–2 mm de la profundidad simulada (mediana), y todos los puntos de la garra quedan a < 3 mm de él.
  - **La cámara simulada no ve más cerca de ~0,17 m:** el 50–59 % de los píxeles de la garra no tienen profundidad.
  - **Sin sacarla:** en el último cuadro el 27–35 % del primer plano era garra (137–178 de 512 puntos).
  - **Sacándola:** ningún punto del primer plano queda a < 3 mm de la garra. La herramienta entre los dedos sigue ahí: 79–165 puntos por cuadro.
  - Se quitan unos 1700 puntos por cuadro (mediana).
- **Los datasets reales dan lo mismo:** un episodio de DROID (`episode_0`) y uno de Free-Drive (`episode_434`) del dataset único `v8v9fd_2026-12-06b`
  salen idénticos, arrays y atributos, con el código anterior y con el nuevo.

## Pendiente

- Repetir la comparación y el ensayo con las cinco herramientas escaneadas.
- El HOME3 de la muñeca nueva no es el de los datos reales anteriores: no mezclar los dos datasets sin revisar la home.
