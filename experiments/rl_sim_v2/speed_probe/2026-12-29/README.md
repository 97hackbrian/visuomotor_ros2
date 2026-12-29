# Menos imágenes por segundo simulado (portátil, RTX 4060, 2026-12-29)

Prueba de la parte B de `docs/plans/plan_flujo_sim_rapido_dp_dppo.md` en `new_world_3_v7layout.usda`, una instancia, cámara
nativa, sin política. **Quedó a medias:** el usuario cambió el rumbo hacia la celda del xArm5 antes de medir la fidelidad.

| Ajuste | Velocidad (`/clock`) | Física por actualización | Imágenes por s simulado | Válido |
|---|---|---|---|---|
| Normal (60) | 0,267× | 1 | 42 | sí |
| `SIM_RENDER_HZ=30` | 0,429× | 2 | 45 | sí |
| `SIM_RENDER_HZ=20` o `15`, primer intento | 0,42–0,43× | 2 (debían ser 3 y 4) | 43–44 | no: el timeline se adelanta a la física |
| `SIM_RENDER_HZ=20` corregido, desde el arranque | 0,762× | 3 | **9,5** | no: faltan la mitad de las imágenes |

- **Por qué iba a un paso por cuadro:** el stage declara `timeCodesPerSecond = 60` y Kit avanza 1/60 s por actualización.
- **Tope de 2 pasos:** `minFrameRate = 0` en nuestro arranque; ahora se fija en la mitad de las imágenes pedidas.
- **Cámara:** el ritmo lo da `omni:sensor:tickRate` del sensor (90 en el stage). Pedir 20 exactos se salta una de cada dos.
  Falta probar 25, 40 o 90 (`SIM_CAMERA_HZ`) y volver a medir: con todas las imágenes la ganancia puede ser menor que 0,76×.
- **Sello de `/isaac/joint_states`:** usaba el reloj del sistema; con el modo rápido pasa al simulado (20 por s simulado).
- Opciones apagadas por defecto: `SIM_RENDER_HZ`, `SIM_CAMERA_HZ`, `SIM_VIEWPORT` (`run_headless_system.sh`, `headless_autorun.py`).
- Pendiente: `fidelity.sh` (respuesta del brazo y agarre frente a v7) con la cámara a ritmo completo.
