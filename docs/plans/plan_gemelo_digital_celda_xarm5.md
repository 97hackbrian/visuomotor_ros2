# Plan: la celda real clonada en Isaac Sim (xArm5 + gripper + D435i + base tipo Husky)

Estado (2026-12-29): aprobado por el usuario, con las correcciones de esta versión. En pausa: opción B (DPPO en la escena
reconstruida) y prueba de velocidad.

## 1. Objetivo

Un mundo igual a la celda real, en hardware y sobre todo en software, para **volver a grabar los datos en simulación** y
entrenar un modelo nuevo con la receta de T7. El modelo debe funcionar en la simulación y, con el mismo flujo, en el robot.

- **Ahora:** solo tener el mundo tal cual. No se valida T7 ni ningún modelo. (El 2027-01-01 el usuario pidió probar el T7 como medida de cuánto se parece a la realidad: `experiments/celda_xarm5/2027-01-01_real_model_T7/`.)
- **T7 no se reutiliza:** nunca vio el gripper ni la cámara nueva. Se reutilizan su receta y su cadena de datos.
- **Dónde:** el procesamiento va en `practicas-Disc`. Portátil: código, plan y captura con la D435i.
- El mundo anterior queda intacto: respaldo de solo lectura (185 archivos con `SHA256SUMS`) en
  `/mnt/wdc/backup_bc/isaac_respaldos/isaac_mundo_lite6_2026-12-29` (disco WD); el mundo nuevo es `isaac_worlds/celda_xarm5.usda`.

## 2. Lo que ya está medido

Valores y fuentes en `tools/sim/celda_xarm5/cell_params.yaml`.

| Qué | Valor | Fuente |
|---|---|---|
| Mesa | 70 cm hacia adelante × 74 de ancho, borde a 40 cm del eje del brazo, centrada; altura calculada 44,5 cm | usuario + vista cenital de 24 demos con encoders + ArUco |
| Base | chasis 71 × 51, total 86 × 75, ruedas de 13 cm de radio; suelo a 42,5 cm bajo el brazo; frente del chasis a ~38 cm | usuario + vista cenital |
| Muñeca | el ensamble SolidWorks convierte completo (brazo, acople, D435i, gripper) | conversión de prueba |
| Punta del gripper | 17,7 cm bajo la brida (5 mm son del acople) | CAD + URDF |
| Cámara de color | a 11,1 cm del eje de la garra, centrada con ella e inclinada 18° | CAD (acople v2) |

**Inclinación de la cámara: 18° con la horizontal, 72° con la vertical (acople v2, decisión del usuario, 2026-12-29).** Revisado
en su CAD antes de imprimir:

- El STL coincide con la pieza y está cerrado. La cámara giró con el acople en el ensamble y nada choca.
- Los dos tornillos M6 del gripper y los dos M3 de la cámara quedan en el mismo eje que los agujeros del acople. Los otros dos
  agujeros de la placa no coinciden con nada en la brida ni en el gripper.
- Se ven 54 mm de dedo abierto y 61 cerrado; la imagen tapada es 7,5 % y 6,3 %. El punto de agarre queda a 7° del borde inferior
  (con 12° quedaba a 1°).

**HOME3 para la muñeca nueva:** con el de siempre, la cámara miraría casi en vertical y la mesa saldría cortada. El nuevo deja la
cámara en la misma posición e inclinación que en las demos reales: brida en (0,149, 0, 0,669) m, inclinada 44,6° (juntas en
`cell_params.yaml`). En el robot real se cambia solo al montar el acople.

**Tarea de los datos nuevos (usuario, 2026-12-29):** aproximarse, como hasta ahora, y al llegar **cerrar el gripper en el punto de
sujeción de la herramienta**. No incluye levantar. Cada herramienta necesita su punto de sujeción definido al escanearla.

## 3. El robot clonado en software

El USD lleva una **caja de control virtual** en su Node Graph. Habla el protocolo de red de la caja real (puertos 502 y
30001–30003), así que en el equipo de ROS corre **lo mismo que con el robot**, cambiando solo la IP:

```
ros2 launch visuomotor_bringup xarm5_real.launch.py robot_ip:=127.0.0.5      # simulado
ros2 launch visuomotor_bringup xarm5_real.launch.py robot_ip:=192.168.1.228  # real
```

```
USD (Isaac)                                                    Equipo de ROS (sin cambios)
OnPhysicsStep -> Script Node "caja de control" -> articulación   xarm_driver (oficial) -> xarm5_bridge -> pose_smoother -> policy_node
Cámara D435i  -> mismos tópicos que realsense2_camera            recolector
```

- **Probado sin Isaac (2026-12-29):** el driver oficial reconoció `XF1305 v2.5.1` y recibió el estado a 100 Hz. El puente
  rechazó HOME1, llegó a HOME3, se armó, siguió un objetivo (error 0,0 mm) y abrió y cerró el gripper.
  Código: `tools/sim/celda_xarm5/virtual_control_box.py`; pruebas: `tests/test_virtual_control_box.py`.
- **Ventaja:** el lazo rápido del brazo queda dentro de la simulación y avanza con su reloj. Es lo que faltaba para acelerarla
  sin que el brazo se mueva distinto (`plan_flujo_sim_rapido_dp_dppo.md`, parte A).
- **Probado con Isaac (2026-12-29, portátil):** la caja va dentro del USD y el driver oficial se conecta a ella. El puente rechaza
  HOME1, llega a HOME3, se arma y sigue la trayectoria con 0,3 mm de error, con la cámara publicando. La simulación va a 1,3 veces el
  tiempo real; el mundo anterior iba a 0,27. Uso: `tools/sim/celda_xarm5/README.md`.
- **La tarea nueva, de punta a punta (`check_ros_flow.py`, 7/7):** HOME3, aproximación al punto de sujeción de la tijera provisoria
  (0,24 mm de error) y cierre del gripper, que se detiene sobre los mangos.
- **Reloj:** con una IP `127.x` todos los nodos usan `/clock`, y los plazos y límites del puente van en tiempo simulado.
- **Falta:** detección de colisión, IMU, velocidad real del gripper y la calibración propia del brazo (la nominal difiere 5 mm en
  HOME3; hay encoders y poses de 39 demos para ajustarla).
- Isaac pide permiso para ejecutar Script Nodes: el lanzador ya lo concede.

**HOME1 (todas las juntas a 0) queda bloqueada con herramienta:** la punta quedaría 6,5 cm por debajo del plano de montaje.
Parámetro `homes_blocked_with_tool` del puente.

## 4. Fases

| Fase | Trabajo | Listo cuando |
|---|---|---|
| F0. Respaldo | Copia de solo lectura en los dos equipos | **Hecho** |
| F1. Piezas | CAD a USD (`cad2usd.py`), en metros y con los ejes de la brida | **Hecho** en el escritorio; medidas iguales al CAD |
| F2. Robot | xArm5 XF1305 y gripper articulados (URDF oficial), acople v2 y D435i (`build_robot.py`) | **Hecho**: brida a 0,5 mm de la cinemática del puente; sostiene la pose (0,004°), sigue objetivos a 0,5 rad/s con 0,2° de retraso y el gripper cierra en 1 s con 30 N (`check_cell.py`) |
| F3. Ambiente | Husky redimensionada con ruedas sin deformar, suelo anterior en plano, mesa blanca, ArUco 12 y 14, luz (`build_cell.py` → `celda_xarm5.usda`) | **Primera versión hecha**, ya con el robot: medidas exactas, ArUco a 5–7 píxeles de la foto real y el mismo encuadre desde la muñeca |
| F4. Software | Caja virtual en el Node Graph; tópicos de la D435i (color, profundidad, info) (`build_graph.py`) | **Hecho en la portátil**: el launch del robot real funciona cambiando la IP (`check_ros_flow.py`) |
| F5. Herramientas | Escaneo de las 5 (`docs/escaneo_3d/README.md`) | Diferencia ≤ 1 mm con calibre y visto bueno del usuario |
| F6. Datos | Experto en simulación, a 20 Hz y con el formato del dataset real: cinco catálogos de 400 (`experiments/celda_xarm5/catalogs_v1/`) | **Hecho el 2027-01-01:** 2000 demostraciones, 0 con fallas; dataset congelado y verificado |
| F7. Modelo | Un solo modelo con selector (conocimiento 27, §5c), con la receta de T7; velocidad, DPPO e Isaac Lab | Después de F6, cuando el usuario lo diga |

F1–F4 avanzan con una tijera provisoria. F5 va en paralelo.

## 5. Antes de usar el gripper en el robot real

1. Subir el piso de la brida: hoy es 0,15 m y la punta quedaría bajo la mesa. Con 2 cm de margen, ≥ 0,22 m con la mesa baja
   y ≥ 0,33 m con la elevada.
2. Volver a identificar la carga (`fd_iden_payload.sh`; hoy 0,111 kg) y la posición de la cámara (`tools/xarm5/vio_gt/`).
3. Unificar el umbral de cierre (−0,001 en el puente, −0,005 en la simulación).
4. Tornillos M6 del gripper 5 mm más largos: es lo que suma la placa del acople entre la brida y el gripper.

## 6. Riesgos

- **Tamaño frente al gripper:** abre ~8,5 cm. El tanque del rociador y la canasta del recolector parecen más anchos: habrá que
  tomarlos por el mango o el cuello.
- **Imagen simulada frente a la real:** es el riesgo principal al pasar al robot. Se ataca con el escaneo, la luz ajustada a las
  fotos y variación de luz y texturas en los datos.
- El escritorio no es del usuario: cada fase terminada se copia a la portátil.
