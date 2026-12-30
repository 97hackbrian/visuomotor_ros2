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

## Pendiente

- Repetir la comparación y el ensayo con las cinco herramientas escaneadas.
- Para la receta de T7 (geometría auxiliar), `build_geometry_targets.py` necesita dos ajustes con datos simulados: escala de profundidad 1,0 y sacar la garra
  de la nube de puntos.
- El HOME3 de la muñeca nueva no es el de los datos reales anteriores: no mezclar los dos datasets sin revisar la home.
