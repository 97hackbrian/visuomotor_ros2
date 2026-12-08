# 23. Dataset único v8 + v9 + Free-Drive, corrección de la mesa elevada y archivo al disco WD (2026-12-06)

## 1. Qué es
- **Derivado:** `datasets/demonstrations_real_v8v9fd_xarm5.zarr`, rehecho por `tools/xarm5/make_combined_training_set.sh`.
  - Contenido: 469 demos y 165 978 cuadros. v8 230 (DROID, mesa base), v9 204 (DROID, herramienta a otras alturas) y
    Free-Drive 35 (encoders).
  - Arrays: los de siempre, más `depth` (uint16 mm, 256²) y `cam_pose_base`.
  - Acompañantes: `_geom.zarr` (lote de nubes para 5a), `_episodes.csv` y `_val_episodes.json`.
- **Copias congeladas (funcionales):**
  - `_2026-12-06`: la usó T1 (R1, sin estado). Tiene las etiquetas viejas de v9: 47 demos v9 con la z 10,4 cm baja.
  - `_2026-12-06b`: la usan T3 (R2) y T6 (R2 + 5b). Toda v9 está corregida.
  - Las dos son idénticas al byte salvo esas 47 demos, que difieren en +0,104 m exactos en la z de estado, acción y `cam_pose_base`.
- **Congelar desde el armado verificado sin esperar el lote de nubes:**
  `DATASETS_DIR=datasets/_work_<ds> tools/xarm5/freeze_training_set.sh <ds> <etiqueta>`, y después mover la copia a
  `datasets/`.
  - Una carpeta de solo lectura no se puede mover a otro directorio: hay que darle `chmod u+w` solo a la raíz, moverla
    y volver a quitarle el permiso.
  - Hay que moverla antes de que el armado termine, porque al final hace `rm -rf` del directorio de trabajo.

## 2. La mesa elevada (+10,4 cm)
- **v9:** las poses se anclan con PnP a los ArUco, que van pegados a la mesa y subieron con ella. Con la mesa elevada,
  toda la trayectoria de DROID queda 10,4 cm más BAJA. `apply_support_correction` le suma +dz a `state`, `action` y
  `cam_pose_base` (`build_combined_training_set.py:370`).
- **Free-Drive:** la pose sale de los encoders y no necesita corrección. Sus demos elevadas (0028–0038) miden la
  plataforma: 0,104 m.
- **Etiquetas:**
  - El detector (borde del panel amarillo de la Husky respecto del plano de la mesa) y la mayoría temporal fallaron en
    56 de las 223 demos v9, por encuadres con poco amarillo visible y por el mantel corrido.
  - El usuario confirmó el 2026-12-06 que TODA la sesión v9 se grabó con la mesa elevada
    (`experiments/support_raise/v9_labels_user_2026-12-06.json`).
  - Lección: si la sesión tuvo una sola configuración, lo que recuerda el operador vale más que el detector. Hay que
    preguntarlo antes de suavizar etiquetas.
- **Validación de la corrección:** z del plano de la mesa medida por episodio, en `link_base`, con la corrección aplicada:

  | Fuente de la pose | Mesa base | Elevada | Δ |
  |---|---|---|---|
  | Encoders (Free-Drive) | 0,033 m (n 24) | 0,137 m (n 11) | 0,104 |
  | DROID (v8 base / v9 elevada) | 0,045 m (n 230) | 0,152 m (n 204) | 0,107 |

  - DROID queda 1,2–1,6 cm por encima de los encoders: es el sesgo de tamaño de los ArUco (conocimiento 19 §10).
  - Ni los encoders reproducen los 0,015 m medidos con cinta: el desfase común de profundidad y extrínseca es de ~1,8 cm.
- **Atención:** `z_table_start_m` se mide ANTES de la corrección. Su valor corregido es
  `z_table_start_m + pose_z_correction_m` (`analyze_combined_dataset.py`, `table_planes`).

## 3. Partición de validación
- `_val_episodes.json` se estratifica por altura de la herramienta. Al corregir las etiquetas cambió la lista: 16 demos v9.
- Para comparar T1, T3 y T6 se usa SIEMPRE la lista de T1 (`_2026-12-06_val_episodes.json`). `train.py` solo exige
  que los episodios existan.

## 4. Evaluación
- `datasets/evaluations_real_v8v9fd_xarm5/` (`analyze_combined_dataset.py`), fig1–fig9.
- `fig9_tcp_trajectories_base_frame` muestra el TCP en `link_base` (`state[0:3] + home_xyz_m`, porque
  `relative_coordinates` es true) en X–Z, Y–Z y X–Y, con un color por fuente.
  - Los planos de la figura: la mesa base es la mediana medida; la plataforma es la base más `support_raise_m`; la
    leyenda trae además el control medido.
- Lectura de la figura:
  - Las demos v9 con la herramienta sobre la mesa terminan ~10 cm más arriba que v8 (0,40–0,46 m frente a 0,30–0,36 m).
  - 3 demos v9 con la herramienta en la mano (51–63 cm) terminan por encima de la caja del puente (z ≤ 0,75 m).

## 5. Cambio condicionado y plazo de entrenamientos
- `tools/training_switch.sh` aplica la regla del usuario del 2026-12-06.
  - A la hora de decisión: ¿bajó el ADE o el FDE al menos 1 %, o subió el F1 del término al menos +0,01, en la última
    hora frente al mejor anterior?
  - Si no, detiene el entrenamiento limpio al cerrar su próxima evaluación y lanza la cola. Si sí, le da 1 h más.
  - Opcional: un plazo duro para el siguiente entrenamiento, que deja la marca `DEADLINE_STOP`; `run_training_queue.sh`
    la acepta como fin válido.
- Lo que ya hizo: a las 10:00, T1 estaba ESTANCADO (+0,20 % en ADE). Se detuvo en la época 80 y T3 arrancó a las
  10:13, con plazo a las 09:30 del 7/12.
- `eval_metrics.csv` está en UTC (reloj del contenedor); el host está en UTC−3.

## 6. Archivo al disco WD
- Lo que no se usa ahora quedó en `/mnt/wdc/backup_bc/visuomotor_ros2_archivo_2026-12-06/`.
  Lista, motivos y comandos para restaurar: `experiments/dataset_archive/2026-12-06/README.md`.
- Método:
  - pocos archivos: `rsync -rt` + `sha256sum -c`;
  - zarr con cientos de miles de archivos, symlinks o permisos que conservar: UN `.tar` verificado miembro a miembro,
    releyéndolo desde el disco. NTFS va a ~40 archivos/s con archivos chicos.
- El original se borra solo si la copia coincide.

## 7. Elección de las épocas de T1 y T3 para el robot (2026-12-07)
- **Método.** `replay_policy_offline.py` con la ruta de la Jetson (auto-stop 0,60 × 5) sobre las 48 demos de prueba
  del dataset `06b`: 23 v8 (las de validación de e125), 20 v9 y 5 Free-Drive.
  - Épocas probadas: T1 35/50/65/80, T3 35/65/100/130/180, y e125 como referencia.
  - Criterio fijado antes de ver los resultados: menos fallas (sin parar + prematuras > 1 s); después, menor error de
    parada mediano.
  - La ganadora se confirma con 3 semillas y con el lazo cerrado simulado.
  - Comparación: `experiments/replay_v8v9fd_T1_T3/` (README y summary.json).
- **Resultado: época 35 en los dos.**
  - Las épocas posteriores suman de 2 a 4 fallas aunque el ADE mejora menos de 0,5 mm. Igual que en v8, con más épocas
    empeora la decisión de parar.
  - En las 20 demos v9, e125 no para en 7. T1 e35 para en las 20, en 3 semillas; T3 e35 en 19 (falla en
    `episode_412`, 33 cm).
  - Lazo cerrado simulado: 0 rechazos y auto-stop 8 de 8.
- **Lecciones:**
  - En la reproducción, una demo sin parada mide su «error de parada» con el último comando, que va pegado a la demo
    (*teacher forcing*). Así, la mediana con las demos sin parada favorece al modelo que no para. Hay que informar el
    error solo de las demos donde para y contar aparte las que no paran.
  - 8 demos fallan en todos los modelos, e125 incluido, así que no distinguen entre épocas:
    - 4 son v8 fuera de alcance;
    - 4 paran más de 1 s antes del final etiquetado, a 1–4 cm de la meta. Lo más probable es la etiqueta; está por
      revisar.
  - Las reproducciones casi no cargan la GPU (~0,3 GB y 50 % con 3 en paralelo; ~27 s por demo). Conviene correr 6–7 a
    la vez.
  - Pausar un entrenamiento: `touch <run>/STOP` justo al cerrar una época. Guarda `training_state.pt` en ese paso;
    después corre una evaluación final y sale. Reanudar con `train_with_monitor.sh <run> --resume`.

## 8. T1 e35 y T3 e35 en el robot (2026-12-07)
- **Parada por el done (intentos 1–11, herramienta libre: en la mesa, en la mano, a otras alturas):** 11/11 paradas
  automáticas sobre la herramienta, a su altura (TCP final 0,39–0,69 m). Confirma lo que mostró la reproducción
  (§7): e125 no paraba con la herramienta elevada.
- **Modo libre (12–42, el done no detiene):** el done cruzó en 19/31. T3 18/26 y T1 1/5: en modo libre T1 sigue
  bajando y pierde el encuadre.
- **Generalización:**
  - Sí: el mantel doblado (madera), la herramienta en la mano y pinzas de otro color como distractores.
  - No: otro objeto naranja grande (fue a la caja) ni el borde del alcance.
  - Las demos tienen una sola herramienta sobre mantel blanco. Para robustez a distractores harían falta demos con
    distractores, o aumentos de datos con objetos y colores.
- **Pendiente:** comparar T1 y T3 en las mismas posiciones fijas con la parada por el done; a T1 solo se lo probó
  en 4 + 5 intentos.
- Registro: `experiments/xarm5_real_trials/2026-12-07/NOTES.md`.

