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

## 9. Entrenamientos T6 (R2+5b), T4 (R0) y T5 (R1+5b) en el equipo de escritorio (2026-12-11)
- **Entorno:** i9-13900K, RTX 4090 (24 GB, driver 580.196.07), 62 GiB RAM, entorno conda `visuomotor_train` (Python 3.12.3, PyTorch 2.14.0+cu130). Dataset `demonstrations_real_v8v9fd_xarm5_2026-12-06b.zarr` y validación común `_2026-12-06_val_episodes.json` (48 demos). Checkpoints cada 10 épocas (`--save_every 10`, `--eval_every 5`, ~2,2–2,3 GB por corrida).
- **Rendimiento en la RTX 4090:** 1 corrida ~20,3 pasos/s; 2 simultáneas ~26,7 pasos/s (13,1 + 13,6); 3 simultáneas ~27,0 pasos/s (9,0 + 9,0 + 9,0), 10,6/24 GB VRAM y ~24/62 GiB RAM.
- **Resultados en validación (`eval_metrics.csv`, 48 demos, muestreo completo):**
  - **T6 (`R2+5b`, dropout $z$ + PointCloud, 150 ép.):** mejor `done F1` = **0,819** (e75; en checkpoints guardados: **0,818** en `epoch_70` y `epoch_150`, **0,817** en `epoch_80` y `epoch_130`, sin degradar al avanzar las épocas); mejor `ADE / FDE` = **9,19 / 15,92 mm** (e125/e145).
  - **T4 (`R0`, estado completo sin PointCloud, 150 ép.):** mejor `done F1` = **0,806** (`epoch_40` y `epoch_70`); mejor `ADE / FDE` = **9,14 / 15,86 mm** (`epoch_80`).
  - **T5 (`R1+5b`, sin estado + PointCloud, 150 ép.):** mejor `done F1` = **0,793** (e45; `0,791` en `epoch_40/50/60`, cae a `0,776` en e150 por caída de recall); mejor `ADE / FDE` = **9,20 / 15,92 mm** (e105).
- **Reproducción offline de la ruta de la Jetson (`experiments/replay_v8v9fd_T4_T5_T6/`, 48 demos, auto-stop 0,60 × 5, 3 semillas):**
  - **Gana `epoch_40` en los tres modelos** (la más cercana a la época 35 con `--save_every 10`). En épocas tardías (`e70–e150`), aunque en T6 el `done F1` por ventana aislada llega a `0,818–0,819`, sube la precisión (`0,81 → 0,86`) a costa del recall (`0,80 → 0,78`), aumentando las demos sin sostener 5 pasos seguidos ≥ 0,60 (de `4` a `5–6` sin parar).
  - **T4 e40 (`R0`):** `10 / 11 / 11` fallas en semillas `0/1/2` (`2–3` sin parar, `1` en v9); error de parada donde para: mediana **`17,7 / 16,4 / 16,1 mm`**, p90 **`31,4 / 35,6 / 32,4 mm`**. Empata con `T3 e35` (`10 / 9 / 12` fallas).
  - **T6 e40 (`R2+5b`):** `11 / 12 / 13` fallas (`4 / 4 / 6` sin parar, `1` en v9); error donde para: mediana **`16,0 / 15,0 / 18,2 mm`**, p90 **`30,4 / 34,4 / 30,8 mm`**. Mejora en Free-Drive (`2` fallas, `14,4 mm` vs. `3` y `19,3 mm` de T3) y en alturas baja (`10,1 mm`) y media (`1` falla, `15,5 mm`), pero no reduce el total de fallas en *teacher forcing* frente a `T1/T3/T4`.
  - **T5 e40 (`R1+5b`):** `12 / 11 / 15` fallas (`3 / 2 / 5` sin parar); error donde para: mediana **`16,9 / 13,4 / 19,0 mm`**, p90 **`34,8 / 39,7 / 37,8 mm`**. Sin estado propioceptivo, la nube sola no supera a `T1 e35` (`9 / 9 / 11` fallas).
- **Archivado al disco WD y liberación de `$R` (2026-12-11):** las 3 carpetas completas (`visuomotor_core/outputs/<run>` + `.launch` + `.stdout`) quedaron en `/mnt/wdc/backup_bc/train_dec_v1/runs/` con `SHA256=OK` y `COMPARE=OK` (`archivo.log` y `SHA256SUMS`), y se borraron de `$R` a pedido del usuario:
  - `train_real_v8v9fd_R0_relative_ee_e150.tar`: `2 308 157 440` B, sha256 `bf5d1d4173de5e86d23a2fbc5384823f45a7f17066cc60865ab530aa8e1aa641`.
  - `train_real_v8v9fd_R1_5b_relative_ee_e150.tar`: `2 378 301 440` B, sha256 `f76b63d880daa80bc6c232d996294a6f783eab266c3cae63bf9be57df27557b8`.
  - `train_real_v8v9fd_R2_5b_relative_ee_e150.tar`: `2 388 879 360` B, sha256 `8feb7b3c1258e5da1fb3f4fc65c5d75fcd73ca5878176032796da994491b8701`.
- **Estado frente al hardware real:** T4, T5 y T6 (y sus `epoch_40`) **NO se han probado en el robot**; el xArm5 y la Jetson estuvieron apagados durante todo este proceso (entrenamientos, reproducciones offline y archivado). Todo resultado es offline (reproducción de la ruta de la Jetson en las 48 demos de prueba, 3 semillas). Para probarlos en el robot hay que extraer `checkpoints/epoch_40` de los `.tar` en `/mnt/wdc/backup_bc/train_dec_v1/runs/`, porque las salidas locales se borraron.

## 10. Barrido offline del auto-stop (umbral × paciencia) de T4, T6 y T5 (2026-12-12)
- **Datos y método:** 24 reproducciones con `replay_policy_offline.py --save-traces` sobre `06b` (mismas 48 demos y `--params` que el §9): T4 y T6 en e40/e70/e150, T5 en e40/e150, semillas 0–2. `tools/xarm5/sweep_autostop_from_traces.py` evalúa umbral 0,30–0,80 (paso 0,05) × paciencia {1, 2, 3, 5, 8, 10} con la lógica de la ruta de la Jetson. La selección honesta es **leave-one-out (LOO) por demo** (se elige con 47 y se evalúa en la que queda fuera), solo con paciencia ≥ 3. Falla = sin parar + prematura (> 1 s antes del done); las tardías se informan aparte.
- **Verificación:** las 24 trazas coinciden exacto con su `replay_report.json` (`autostop_step` de cada demo con 0,60 × 5, `autostop_rate`, `premature_stops` y los 16 puntos del barrido). En e40, las fallas con 0,60 × 5 son idénticas a la tabla del §9 en las 9 combinaciones (diferencia 0).
- **Resultado:** con cada época calibrada y medida por LOO, e40 gana en los tres modelos (T4 11,3 frente a e70 12,0 y e150 12,3; T6 10,3 frente a 13,0 y 12,0; T5 13,7 frente a e150 14,7). Con cada modelo calibrado por LOO quedan T6 e40 10,3 [10–11], T4 e40 11,3 [11–12] y T5 e40 13,7 [13–14]; con 0,60 × 5 eran T4 10,7, T6 12,0 y T5 12,7. Ese "orden calibrado" **no sirve para comparar modelos**: pone a T6 con la calibración que lo mejora frente a T4 con una que lo empeora (ver la revisión abajo). Solo **T6 e40 0,70 × 10** mejora de forma estable dentro de T6 (47/48 pliegues lo eligen): 12,0 → 10,3 fallas y mediana de parada 16,4 → 13,1 mm (p90 31,9 → 24,4 mm). Costo: prematuras 7–8 → 3–5, sin parar 4–6 → 5–7 (en v8, 3/3/5 → 6/4/5), tardías 3–7 → 6–9 y +0,25 s de paciencia (10 pasos frente a 5, a 20 Hz). En T4 y T5 la calibración LOO empeora (11,3 y 13,7 frente a 10,7 y 12,7): **no cambiar**.
- **Revisión (2026-12-12, portátil):**
  - **Datos:** el mismo script sobre las trazas de T1 y T3 e35, con 3 semillas y 13/13 trazas verificadas exactas.
  - **Resultado (0,60 × 5 → LOO):**
    - T1: 9,7 → 9,3; elige 0,50 × 10 en 47/48 pliegues.
    - T3: 10,3 → 13,3, con pliegues inestables.
  - **La calibración con 48 demos no es robusta:** mejora a T1 y T6 y empeora a T3, T4 y T5.
  - **Comparación justa entre modelos, con el mismo 0,60 × 5:** T1 9,7 ≤ T3 10,3 ≈ T4 10,7 < T6 12,0 < T5 12,7. Las
    diferencias de 1–2 demos están dentro del ruido entre semillas.
  - **La falla offline sobrecuenta:** de las 7–9 prematuras de T1/T3, 6–7 paran a ≤ 50 mm de la meta. Éxito por
    distancia (≤ 50 mm): T1 e35 44–45/48, T3 e35 43–44/48 y e125 36/48.
  - **Decisión:** la campaña del robot (`docs/plans/plan_evaluacion_robot_real.md`) usa 0,60 × 5 para todos y éxito por
    distancia. T6 con 0,70 × 10 queda como brazo exploratorio opcional.
- **Estado:** **nada probado en el robot**; `deploy/jetson/config/jetson_policy_params.yaml` sigue en 0,60 × 5. En el robot una demo sin parar es la falla más cara (la política sigue bajando; el piso del vigilante es obligatorio), así que 0,70 × 10 se valida allí antes de adoptarlo. Informe, figura y `summary.json`: `experiments/autostop_sweep_v8v9fd/`; trazas (189 MB, fuera de git): `visuomotor_core/outputs/autostop_sweep_v8v9fd/`, archivadas al WD con `SHA256=OK` y `COMPARE=OK`.


## 11. Incidente del DataLoader en T7 y corrección con spawn (2026-12-12)
- **Síntoma:** en los humos de λ de T2/T7 (06b + `_geom`, 1 época con evaluación), T7 falló 2 de 2 con el
  DataLoader por fork: una corrida desapareció **sin mensaje** en el paso 2302, justo al entrar en la evaluación, y
  la repetición murió en el paso 2103 con `DataLoader worker (pid 212582) is killed by signal: Segmentation fault`
  (`train.py:522`, guardando `training_state.pt`). T2 completó su humo.
- **Evidencia:** sin acceso al journal del kernel ni a los cores (`bd` no está en `adm`/`systemd-journal`, no hay
  `coredumpctl`, `/var/crash` vacío, `ulimit -c` = 0), la causa raíz no tiene nombre. 4 pruebas de estrés de 2 épocas
  (control con sidecar; sin sidecar; Blosc sin hilos; `pin_memory=False`) pasaron todas, así que no aislaron al
  sidecar. Las pre-pruebas de 1 época con `pin_memory=True` abortaban **al salir** con `malloc(): invalid
  next->prev_inuse (unsorted)` (rc=134), también sin sidecar; el aborto desaparece con `del loader + gc.collect()`.
  `numcodecs` 0.13.1 ya desactiva Blosc con hilos en procesos forkeados (`blosc.pyx`), así que ese flag no era la
  palanca. El estrés no reproducía el fork de `evaluation.py` (loaders de 2 workers creados con CUDA y
  `torch.compile` calientes).
- **Corrección:** `multiprocessing_context=("spawn" if num_workers > 0 else None)` en el DataLoader de `train.py` y
  en los dos de `evaluation.py` (commit `637491a`, sin push). Con fork T7 falló 2/2; con spawn pasó 2/2 (`T7c` y
  `T7d`, época completa + evaluación: ADE val 18,61 y 18,31 mm; done F1 0,559 y 0,515). No cambia datos, sampler,
  modelo ni pérdida.
- **λ de 5a:** regla del plan §8.5 con `grad_ratio` = ‖∇L_dif‖/‖∇L_aux‖ en pasos ≥ 1000. T2 0,1039 (IQR
  0,0876–0,1354, n=27); T7c 0,0824, T7d 0,0659, T7c+T7d 0,0706 (IQR 0,0559–0,1038, n=54). El humo T7 fallido dio
  0,0974 y no entra: r_T7 se definió con T7c/T7d. min = 0,0706 → λ = 0,5 × 0,706 = 0,353 → **0,35**.
- **Corridas finales:** `train_real_v8v9fd_R1_5a_relative_ee_e150` (T2, `--state_conditioning none`) y
  `train_real_v8v9fd_R0_5a_relative_ee_e150` (T7, `full`), 150 épocas, `--save_every 10 --eval_every 5`,
  `--aux_grad_ratio_every 1000` (sin `--aux_warmup_steps`: calentamiento por defecto de **12 000 pasos**, el diseño
  de 5a del plan §8), λ = 0,35, juntas con `TRAIN_ALLOW_CONCURRENT=1`.
- **Relanzamiento (2026-12-12 14:48):** el primer intento (14:36) usó por error `--aux_warmup_steps 0`, un valor solo
  del humo para medir `grad_ratio` con el peso completo. Se detuvo a las 14:47 con `STOP` (T2 época 3, T7 época 2) y se
  borraron sus salidas parciales (598 MB + 600 MB; la base de datos conserva dos registros parciales con esos
  nombres). El relanzamiento, desde cero y con los mismos nombres, usa el calentamiento por defecto de 12 000 pasos.
- **Estado:** nada de T2/T7 probado en el robot. Registro: `experiments/replay_v8v9fd_T2_T7/README.md`.
- **Cuelgue de las corridas finales (2026-12-12, noche):** T2 quedó en la época 110 (checkpoint hasta e100) y T7 en la
  110 (checkpoint e110). T2 murió a las 21:24:23 tras la evaluación de e110 con `free(): corrupted unsorted chunks`;
  T7 a las 21:35:12 en el límite de la época 115, sin mensaje. Los dos quedaron en `Ssl` sobre `anon_pipe_write`, con
  un worker spawn vivo y otro zombi y ~6 GiB de VRAM cada uno; el vigilante no los detectó (proceso vivo) y salió por
  timeout a las 04:08 del 2026-12-13. Se mataron con SIGKILL y no se reanudó: se decidió evaluar lo guardado.
- **Inestabilidad del equipo en las reproducciones (2026-12-14):** con 2 replays en paralelo, 16 de 21 murieron con
  SIGSEGV (rc=-11) o SIGILL (rc=-4), al cargar o a mitad de episodio; no era el checkpoint (T2 e20 completó al
  repetirlo solo). El equipo es un **i9-13900K** (Raptor Lake, la familia con degradación conocida), microcódigo 0x133
  y BIOS 3201 (2026-01-15); los síntomas son corrupción de memoria. Workaround: un replay a la vez, 1 hilo de
  BLAS/OpenMP y `taskset -c 16-31` (núcleos E); así completó e20. Sin acceso al log del kernel (sin `adm` ni sudo)
  para confirmar MCE. Hasta revisar el CPU (BIOS/Intel Default o RMA), el escritorio no es fiable para entrenamientos
  o evaluaciones largas en paralelo. Detalle en el §8 del README de T2/T7.
- **Evaluación y elección de época de T2/T7 (2026-12-14):** semilla 0 en los 21 checkpoints supervivientes y semillas
  1 y 2 en las ganadoras; 21 + 4 replays, todos completos con el workaround de los núcleos E. **T2 e30** = `10 / 11 / 14`
  fallas (s0/s1/s2; mediana de parada si para 17,4 / 16,6 / 18,3 mm; e20 y e10 quedaron a una falla en s0) y
  **T7 e30** = `8 / 7 / 9` (17,4 / 14,1 / 17,9 mm), el T con menos fallas de los tres renders. Para comparar:
  T4 e40 `10/11/11`, T6 e40 `11/12/13`, T5 e40 `12/11/15`. Offline, sin robot.
  **Archivo:** carpetas completas en `/mnt/wdc/backup_bc/train_dec_v1/runs/`
  (`train_real_v8v9fd_R1_5a_relative_ee_e150.tar`, 1 971 886 080 B; `..._R0_5a_...tar`, 2 112 040 960 B; `tar -df`
  COMPARE OK y sha256 recomprobado desde el WD) y paquetes `deploy_bundles/T2_e30`, `T7_e30`, `T4_e40`, `T5_e40` y
  `T6_e40` con `SHA256SUMS` verificado. T1/T3 (e35) siguen sin aparecer en el WD ni en el escritorio.
