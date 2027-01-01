# Cinco catálogos de demostraciones, con las cinco herramientas en la mesa en un tercio de ellas (2027-01-01)

**Pedido del usuario:** un catálogo por herramienta, de 400 demostraciones; la mitad como su mesa real y el resto repartido entre las demás condiciones; en una parte de cada catálogo (30 a 35 %), las cinco herramientas en la
mesa y el robot va solo a la del catálogo. Es para un solo modelo con selector, y sirve igual para cinco modelos separados o para uno sin selector. **Autorizado y en grabación desde las 17:27 del 2027-01-01**; lo de abajo
hasta «Cuánto tarda» es el plan, el cálculo y el ensayo previos.

## Qué lleva cada catálogo

| | Solo su herramienta | Las cinco en la mesa | Total |
|---|---|---|---|
| Como la mesa real | 130 | 70 | 200 |
| Al aire libre | 130 | 70 | 200 |
| **Total** | **260** | **140** | **400** |

Los cinco tienen exactamente los mismos porcentajes en todo (`tools/sim/celda_xarm5/demo_recipe.yaml`; `demo_recipe.py --per-tool 400`): mesa elevada 30 %, las cinco luces de afuera, ArUco tapados, hojas, viento, polvo, rama y
quien pasa. El plan con el lugar de cada herramienta es `../catalogs_v1/plan.json`.

## Por qué la misma escena se graba para dos herramientas

Si solo la pedida queda al alcance del brazo, es también la más cercana al robot en el 40 a 50 % de las escenas (sorteo de prueba, 46 y 40 escenas): un modelo podría aprender «ve a la más cercana» y no mirar el selector. Por
eso siempre quedan dos al alcance, y la escena se graba yendo a cada una.

- Son 350 escenas para 700 demostraciones. Cada pareja de herramientas aparece 35 veces, y cada herramienta se pide 70 veces en la mesa real y 70 al aire libre.
- La escena es idéntica desde los dos catálogos: mesa, luz, papeles, hojas, rama y la hoja que vuela (`tests/test_environment_node.py`, `test_a_shared_scene_is_the_same_one_from_both_catalogues`).
- En el plan final, ir a la más cercana acertaría el 41 %.

## Qué hubo que cambiar

- **El programa del ambiente** (`environment_node.py`) admite `others`: más herramientas en la misma mesa. Lo que rodea se coloca mirando a todas por igual: ninguna hoja donde cerraría la garra sobre cualquiera, ninguna
  tapada más del 30 %, la rama del lado contrario a las dos que están al alcance.
- **Los lugares se calculan una vez** (`plan_catalogs.py`), sin abrir el simulador: 3 cm entre herramientas; la garra y la cámara bajan hacia cada una de las dos sin acercarse a menos de 2 cm de otra; las dos, a la vista desde
  HOME3. Con la mesa elevada la cámara queda 10 cm más cerca, y de las otras tres se acepta que se vea la mitad.
- **El grabador** sigue el plan, comprueba que la escena salga igual (`scene_sha`) y no guarda una demostración si mueve otra herramienta más de 3 mm.
- **El evaluador** dice a cuál herramienta fue el brazo.

## Comprobaciones

Mundo `ba55d4d12d53119e` (huella completa `6932f1be2e719dc4`, la misma en los dos equipos). Plan `bc61f1ccd73a5e53`.

| Qué | Resultado |
|---|---|
| Las escenas con una sola herramienta, antes y después del cambio | 800 de 800 idénticas en números (posiciones v10 y v10_b, con dos ambientes cada una); en el simulador, 12 imágenes difieren 0,5 a 0,9 niveles de 255, el grano del dibujado |
| Nada atraviesa nada (`check_leaves.py`, mallas reales) | 1650 escenas, 3050 herramientas y 7582 hojas: 0 problemas. La herramienta más tapada se ve al 73 % |
| El brazo no cruza la rama ni la hoja que vuela (`check_clearance.py`) | 350 recorridos con las cinco en la mesa: 2,7 cm o más de la rama y 9,1 de la hoja |
| La misma escena en otro procesador (sin AVX) | 2000 de 2000 |
| **Experto con las cinco en la mesa** (`evaluation_v11/all_tools.json`, portátil) | **200 de 200**, siempre a la pedida; las otras se movieron 0,0 mm; el brazo nunca a menos de 18,2 mm de sí mismo |
| Experto con una sola (`one_tool.json`, escritorio) | **200 de 200**; nunca a menos de 18,2 mm de sí mismo. Las 200 escenas son las que calcula la portátil |
| Driver y puente del robot real contra el robot simulado, con las cinco en la mesa (`check_ros_trials.sh`) | 10 casos de 10, 10/10 en cada uno; error de llegada 0,28 mm o menos |
| Ensayo del grabador, sin guardar nada | **449 de 449 al primer intento:** portátil, 50 de cada catálogo (`rehearsal_laptop.txt`) y 133 más con las cinco en la mesa (83 de `fruit_picker`, 50 de `fruit_shears`); PC de escritorio, 66 de `fruit_picker` |

## Cuánto tarda y cuánto ocupa

| | Portátil | PC de escritorio | Total |
|---|---|---|---|
| Parte de cada catálogo | 288 (72 %) | 112 (28 %) | 400 |
| Demostraciones | 1440 | 560 | 2000 |
| Por hora, con dos simuladores | 477 (medido) | 195 (medido) | |
| Tiempo | 3,0 h | 2,9 h | **unas 3 h**, a la vez |
| Disco (55,5 MB cada una, medido) | 80 GB, con 179 libres | 31 GB, con 1,4 TB libres | 111 GB |

Solo con la portátil serían 4,2 h; solo con la PC de escritorio, 10,3. Por eso se repartió. Los equipos están en redes distintas y la PC de escritorio solo tiene wifi: lo de la portátil le llega por croc mientras se
graba, en copia liviana (`share_catalogs.sh`). Se pesa una de cada seis en el ensayo, sin escribirla: de 50 MB (hoz) a 65 (rociador).

## Lo que esto no dice

- El experto sabe dónde está la herramienta: que la alcance no dice nada de si un modelo aprenderá a elegirla.
- Un modelo entrenado con esto ve siempre una o cinco herramientas, nunca dos o tres.
- El 35 % con las cinco es una decisión del usuario, no un óptimo medido. En los estudios revisados (DeL-TaCo, ICLR 2023; MOO, CoRL 2023) todas las escenas tienen varios objetos.
