# Traspaso al escritorio: terminar el mundo de la celda (2026-12-29)

La portátil queda apagada. Todo lo que falta del **ambiente** se hace en `practicas-Disc`, y la portátil hace `git pull` cuando esté
terminado. Contexto: `docs/plans/plan_gemelo_digital_celda_xarm5.md`; uso: `tools/sim/celda_xarm5/README.md`.

## Reglas

- **Solo el ambiente y el escaneo.** No grabar datos (F6) ni entrenar (F7) sin un pedido del usuario.
- Tarea de los datos futuros: aproximarse y cerrar el gripper en el punto de sujeción de la herramienta, sin levantar.
- El equipo no es del usuario: todo en Docker y en `/mnt/datadrive/hackbrian`, sin `sudo` ni instalar nada en el host.
- El CAD del acople, sus renders y las fotos de `misc/` son privados: nunca a git ni a un sitio público.
- Un trabajo pesado a la vez (la CPU de ese equipo es inestable; `.agents/STATE.md` §1).
- `xarm5_bridge.py` y sus parámetros protegen al robot real: no cambiarlos para que una prueba pase.
- Commits en `main`, en inglés y sin atribución a IA. **El push lo aprueba el usuario** (la llave de ese equipo pide su frase).

## Tareas, en orden

| # | Tarea | Listo cuando |
|---|---|---|
| 1 | Cerrar el punto de F5 que esté en curso | Medido y anotado |
| 2 | **Instalar la celda** con el paquete recibido y probarla (`run_cell.sh headless`, launch con `robot_ip:=127.0.0.5`, `check_ros_flow.py`) | 7/7; RTF, uso de GPU y VRAM anotados. En rootless está sin probar: si el puerto 502 falla, anotar el error exacto |
| 3 | Abrirla con ventana (`run_cell.sh gui --max-rtf 1.0`) | Se ve y responde igual, o queda anotado qué falla |
| 4 | **Terminar F5, refinado del escaneo** con datos sintéticos: color + profundidad → splat y malla con textura | Error frente a la malla exacta (mediana y p95), 3 cotas, IoU y PSNR; meta ≤ 1 mm e IoU ≥ 0,97. Se reporta también si no llega |
| 5 | **Programa de captura** `tools/scan/` para la D435i (se usará en la portátil) | Ver abajo |
| 6 | Cámara más parecida a la real: ruido y huecos en la profundidad (opcional, por parámetro) e IMU en `/camera/camera/imu` | Ruido 0,3 mm RMS a 28 cm y 2,1 mm en HOME3; huecos 9 % sobre la herramienta (p90 18 %), como en los datos reales |
| 7 | Mantel y luz: arrugas más marcadas y brillo como en la foto real de HOME3 (`referencias/ref_home3.png`) | Comparación lado a lado; ArUco detectables; medias de color a menos de 10 niveles |
| 8 | Varias celdas a la vez: IP (`127.0.0.5`, `.6`, `.7`) y dominio ROS por instancia | RTF total con 1, 2 y 3; `check_ros_flow.py` 7/7 en cada una |
| 9 | Caja virtual: detección de colisión (C31) y rango cartesiano | Pruebas en `tests/test_virtual_control_box.py`; las actuales siguen pasando |

**Programa de captura (5).** El usuario mueve la cámara a mano y ve en vivo qué falta por escanear.

- Entrada: D435i a máxima calidad (color 1920 × 1080, profundidad 1280 × 720), tablero ChArUco A3 (`charuco_board.yaml`) para la escala
  y la posición. Debe correr en la portátil (RTX 4060 de 8 GB) y dentro de Docker.
- En pantalla: el modelo creciendo en vivo (splat si alcanza; si no, malla TSDF), la cobertura por ángulos y avisos de borroso, muy
  cerca o muy lejos, y tablero no visible.
- Guarda por herramienta: imágenes, profundidad en 16 bits, intrínsecos, poses, tiempos y `SHA256SUMS`; más el peso, las cotas medidas y
  el **punto de sujeción**.
- Se prueba sin cámara, pasándole la captura sintética como si fuera la real. Actualizar `docs/escaneo_3d/README.md` con las órdenes
  finales, para que el usuario las siga paso a paso.

## Entrega

1. Commits en `main` y `experiments/celda_xarm5/<fecha>/README.md` con lo medido, sin adornos: qué quedó y qué no.
2. `.agents/STATE.md` al día.
3. Paquete del mundo con `tools/sim/celda_xarm5/pack_cell.sh /mnt/datadrive/hackbrian/celda_paquetes`.
4. Un aviso al usuario en esa sesión, con lo hecho, lo pendiente y el pedido de OK para el push.

## Al volver a la portátil

```bash
cd ~/Documents/gits/visuomotor_ros2 && git pull          # después de que el escritorio haya hecho push
```

El mundo no viaja por git: recibir el paquete por croc y desempacarlo como dice «En otro PC» del README de la celda.
