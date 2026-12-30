# Expertos en lazo cerrado en la celda simulada (2026-12-30)

**Pregunta:** ¿se confirma en el simulador, con el driver y el puente reales, lo que dio el ensayo en papel (`../2026-12-30/`)? No se grabó ninguna
demostración: solo se mide.

**Cómo:** `tools/sim/celda_xarm5/run_experts.py`. Cada intento pide un ambiente, pone la tijera provisoria en una posición del sorteo de Halton
(x de 0,48 a 0,66 m, y de −0,22 a 0,22 m, giro ±60°), sale de HOME3, se aproxima a 20 Hz, cierra el gripper y la levanta 4 cm para saber si quedó sujeta.
Los dos expertos tienen las mismas posiciones y ambientes. Límites del puente: 0,15 m/s y 1 rad/s. El controlador recibe la posición de la
herramienta medida en la física; la cámara no interviene.

## Resultado

80 intentos: 20 posiciones por escenario y experto. Medianas [p10, p90]; los datos, en `exterior.csv` y `mesa_real.csv`.

| | Exterior, PID | Exterior, campo | Mesa real, PID | Mesa real, campo |
|---|---|---|---|---|
| Queda sujeta | 20/20 | 20/20 | 20/20 | 20/20 |
| Duración (s) | 8,10 [7,40, 8,75] | **7,35** [6,74, 7,70] | 7,97 [7,34, 8,61] | **7,12** [6,64, 7,50] |
| Punto de sujeción a la vista | 69 % [64, 74] | **100 %** [100, 100] | 70 % [65, 76] | **100 %** [100, 100] |
| Sacudida (m/s³) | 8,22 [7,91, 8,56] | **0,25** [0,24, 0,26] | 8,29 [7,98, 8,62] | **0,25** [0,25, 0,26] |
| Tiempo quieto | 21 % | **8 %** | 22 % | **9 %** |
| Error en el plano (mm) | 0,05 | 0,01 | 0,05 | 0,01 |

20/20 tiene un intervalo de confianza del 95 % de 84 a 100 %.

- **Los dos sujetan siempre.** La diferencia está en lo que aprendería una política: qué ve la cámara y cómo se mueve el brazo.
- **El campo no pierde de vista el punto de sujeción.** El PID endereza la garra apenas parte y lo pierde un tercio del camino.
- **El campo se mueve unas 33 veces más suave** y llega casi 1 s antes. Es mejor en los 40 pares de intentos.
- El brazo va unos 14 mm detrás de la orden a velocidad máxima (unos 0,1 s), igual para los dos.

`explicacion.png` muestra un mismo intento con los dos (lo dibuja `explicacion.py`): por dónde va la garra, dónde ve la cámara la herramienta y la
velocidad.

## Límites

- Una sola herramienta, provisoria y plana (1,8 cm). Con las cinco escaneadas hay que repetirlo.
- Que un experto sea más suave y vea mejor no prueba que la política salga mejor: eso se decide entrenando con los mismos episodios de cada uno.
- Giro de ±60° en la tabla. Aparte, con giro de ±180°: 10/10 y 9/9 con la mesa baja (`giro180.csv`), y 14/15 (campo) y 15/15 (PID) con la mesa elevada
  (`mesa_elevada_giro180.csv`). La falla fue por alcance: a 69 cm, a los dos les faltó 1 cm para llegar.

## Repetir

```bash
tools/sim/celda_xarm5/run_cell.sh headless          # y el launch del README de la celda, en el contenedor de ROS
python3 tools/sim/celda_xarm5/run_experts.py /tmp/banco --expertos campo,pid --intentos 0:20 --escenario exterior
python3 experiments/expertos/2026-12-30_lazo_cerrado/resumen.py /tmp/banco/resultados.csv
```
