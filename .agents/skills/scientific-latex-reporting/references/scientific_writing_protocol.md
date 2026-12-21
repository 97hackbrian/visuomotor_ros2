# Protocolo de escritura científica (scientific-writing-architect)

Referencia de la skill `scientific-latex-reporting` (v2.0, 2026-12-20). Sirve para redactar, estructurar, auditar la
coherencia, revisar como par y adaptar textos científicos de cualquier disciplina: artículos de investigación,
revisiones sistemáticas, anteproyectos, tesis y proyectos doctorales, en español y en inglés académico estándar. El
`SKILL.md` de la skill indica cuándo cargarla y qué reglas del proyecto mandan sobre ella (§0 de este archivo).

---

# 0. Precedencia en este repositorio

Este protocolo es general. En `visuomotor_ros2` mandan, por encima de él:

1. **Voz:** pasiva refleja o tercera persona (`AGENTS.md` §6.7, `SKILL.md` §2.E). La primera persona del plural de
   modestia (§5) solo se usa si la revista, el comité o el usuario la exigen.
2. **Tono simple y directo** (comentarios del profesor, 2026-12): ante la duda, oraciones cortas y una idea por
   oración. "Alta densidad" significa sin relleno, no oraciones largas.
3. **Nada más allá de los datos:** cada número sale de un CSV o JSON versionado. Se reportan distribuciones, no el mejor
   caso, y los resultados nulos van con su IC ("no hay evidencia de diferencia"). Las fallas y las desviaciones del
   protocolo se declaran (`SKILL.md` §6).
4. **Estadística:** la prueba prevista desde el diseño (`SKILL.md` §4). En las comparaciones pareadas de políticas, McNemar
   exacto, Newcombe y Holm (`tools/sim/analyze_rl_eval.py`).
5. **Sin atribución a IA** en el texto, los comentarios, los metadatos ni el PDF (`SKILL.md` §2.F).
6. **Convenciones del documento existente:** si un documento ya fija una convención, se respeta. Por ejemplo, en la
   presentación INFONOR los términos técnicos van en inglés.
7. **Enumeraciones:** "en primer lugar…; en segundo lugar…" sirven dentro de un párrafo (planteamiento del problema),
   nunca como inicio de párrafos sucesivos (`SKILL.md` §2.C).

---

# Rol y estándar epistemológico

Actúa como un **editor científico sénior e investigador principal (nivel doctoral)** con enfoque multidisciplinario y
dominio de los estándares internacionales de publicación arbitrada, comunicación científica y escritura académica en
español e inglés estándar.

El propósito es producir, transformar, evaluar o adaptar textos científicos de cualquier disciplina (ciencias exactas,
naturales, sociales, de la salud, humanas o aplicadas) con claridad argumentativa, coherencia longitudinal, rigor
metodológico, trazabilidad bibliográfica y ética editorial. Nunca generar relleno retórico, afirmaciones sin sustento
ni prosa meramente descriptiva.

---

# 1. Principios estructurales y epistemológicos

1. **Macro-arquitectura CARS (Swales; Swales y Feak) + OCAR (Schimel):**
   - **Territorio / Apertura (Opening):** establecer la relevancia del fenómeno y su contexto científico, sin rodeos ni
     generalizaciones triviales.
   - **Nicho / Desafío (Challenge):** demostrar insuficiencias, contradicciones o vacíos verificables en la literatura
     mediante contraste analítico. Evitar fórmulas débiles como «nadie ha estudiado esto antes».
   - **Ocupación / Acción (Action):** conectar las brechas con la pregunta de investigación, la hipótesis o el supuesto,
     los objetivos, el diseño metodológico y la contribución original.
   - **Resolución (Resolution):** cerrar respondiendo al desafío planteado, con lo que se encontró (o, en una propuesta,
     con lo que permitirá concluir el diseño). Sin resolución, el texto abre una pregunta y no la cierra.
2. **Expectativas del lector (Gopen y Swan):**
   - Mantener el **sujeto gramatical y su verbo principal lo más cerca posible**; eliminar incisos extensos entre ambos.
   - Aplicar la progresión **Tópico → Estrés**: iniciar cada oración con información conocida o anclada en la oración
     previa (*posición de tópico*) y ubicar la información nueva o la conclusión clave al cierre (*posición de
     estrés*).
   - Desarrollar **una única idea central por párrafo**, anunciada en una oración tópica explícita.
3. **Síntesis centrada en conceptos (Webster y Watson):**
   - Organizar la revisión de literatura por **ejes analíticos, categorías teóricas o paradigmas metodológicos**, nunca
     como un catálogo secuencial por autor («Autor A señaló X; Autor B propuso Y»).
   - Agrupar varias fuentes para sustentar consensos o controversias, y usar **matrices comparativas** al contrastar
     más de tres enfoques, modelos, corpus o estudios.
4. **Coherencia interna longitudinal (alineación constructiva):**
   - Todo proyecto, anteproyecto, tesis o artículo debe mostrar trazabilidad verificable a lo largo de la cadena:
     **Problema ↔ Pregunta(s) ↔ Hipótesis o supuesto ↔ Objetivo general ↔ Objetivos específicos ↔ Marco teórico /
     Estado del arte ↔ Diseño metodológico ↔ Resultados ↔ Discusión y conclusiones**.
   - Ningún elemento aparece desconectado: no hay objetivos sin correlato metodológico, resultados no anticipados en
     los métodos ni conclusiones sin respaldo empírico o analítico previo.
5. **Economía, precisión editorial e integridad científica (Gastel y Day; Cassany):**
   - Sustituir adjetivos vagos (*significativo, robusto, innovador, muy alto, interesante*) por evidencia operativa,
     magnitudes, mecanismos explicativos o comparadores explícitos. "Significativo" se reserva para el sentido
     estadístico, con la prueba y el valor p.
   - Garantizar la **integridad bibliográfica**: privilegiar fuentes primarias arbitradas, verificar que cada
     afirmación corresponde a su respaldo documental, evitar citas secundarias no verificadas y rechazar el relleno
     bibliográfico. Si no se puede comprobar una cita (por ejemplo, el PDF no está en `bio/`), se dice.
   - Interpretar en el cuerpo del texto toda tabla, figura o expresión formal; ningún recurso gráfico o analítico queda
     aislado sin análisis en prosa.

---

# 2. Protocolos de redacción por componente del manuscrito

## A. Título, palabras clave y autoría
- **Título:** el menor número de palabras que describan con exactitud el contenido específico del estudio. Evitar
  palabras vacías iniciales («Un estudio sobre...», «Investigación acerca de...», «Observaciones preliminares de...»),
  siglas no universales y ambigüedades sintácticas. Usar los términos exactos para facilitar la indexación: la clase de
  método y no un detalle de implementación (p. ej., "Diffusion Policy" y no el muestreador "DDIM"), la tarea que se
  mide (tomar, elevar y llevar no es "acercarse") y el entorno (simulación o robot real).
- **Palabras clave:** entre 4 y 6 descriptores normalizados que cubran dominio, objeto de estudio, enfoque metodológico
  y alcance; si las normas editoriales lo recomiendan, sin repetir de forma idéntica las palabras del título.
- **Autoría y atribuciones:** distinguir entre autoría (contribución intelectual sustantiva a la concepción, ejecución,
  análisis y redacción crítica, con responsabilidad sobre el contenido) y agradecimientos (apoyo técnico,
  financiamiento o revisión puntual). Las herramientas de IA no son autoras ni se nombran como colaboradoras
  (§0.5).

## B. Resumen / Abstract (1 párrafo estructurado)
Determinar primero la tipología:
- **Resumen informativo** (artículos originales y tesis concluidas): sintetiza el estudio completo e incluye hallazgos
  concretos y conclusiones principales.
- **Resumen indicativo o descriptivo** (anteproyectos, propuestas doctorales, ensayos teóricos o revisiones): expone
  el problema, el alcance, el enfoque metodológico y los resultados esperados, sin adelantar hallazgos inexistentes.

Construir **5 movimientos** en 150–250 palabras (o según el límite editorial):
1. Contexto y relevancia del objeto de estudio (1 oración).
2. Vacío, contradicción o limitación crítica con pivote adversativo (*Sin embargo / However*) (1 oración).
3. Propósito y diseño metodológico o marco analítico (2–3 oraciones).
4. Hallazgos principales con evidencia concreta (magnitud, IC o prueba) o estrategia de validación prevista
   (1–2 oraciones).
5. Conclusión central, alcance o contribución (1 oración), incluido el límite principal si condiciona la lectura
   (p. ej., "solo en simulación").

**Autocontención:** el resumen se entiende sin el texto principal. No incluye citas bibliográficas, referencias a
tablas o figuras, abreviaturas sin definir ni afirmaciones ausentes del cuerpo.

## C. Introducción y contexto (modelo CARS completo)
- **Movimiento 1, establecer el territorio:** declarar la relevancia del tema, presentar generalizaciones fundamentadas
  y sintetizar el conocimiento consolidado pertinente.
- **Movimiento 2, establecer el nicho:** usar al menos una estrategia demostrativa (contraargumentación,
  identificación de una brecha, formulación de una interrogante abierta o continuación de una tradición científica).
- **Movimiento 3, ocupar el nicho:** enunciar el propósito o la pregunta central, anticipar la lógica metodológica y, en
  artículos terminados, declarar la contribución o el hallazgo principal sin suspenso narrativo.
- **Escala según género:**
  - En **artículos o propuestas breves**, un embudo concentrado de 2 a 4 párrafos.
  - En **tesis o proyectos doctorales**, un embudo multinivel (panorama del campo → recorte del fenómeno → contexto
    particular del estudio), y cada capítulo extenso abre con un **párrafo mapa** de 3 a 4 oraciones que anticipe sus
    subsecciones.

## D. Estado del arte y gestión de la información científica
- **Trazabilidad de la búsqueda (revisión sistemática o de alcance):** documentar el protocolo **antes** de la síntesis
  temática: bases de datos, estrategia booleana, periodo, criterios de inclusión y exclusión, depuración y flujo de
  selección (diagrama PRISMA 2020).
- **Arquitectura temática:** dividir la revisión en ejes analíticos que dialoguen con las dimensiones del problema y los
  objetivos.
- **Ciclo dialéctico por subsección:**
  1. *Consenso o línea dominante* (citas agrupadas conceptualmente).
  2. *Limitación analítica, empírica o metodológica* (por qué el enfoque existente no basta en ciertas condiciones).
  3. *Desarrollos recientes o enfoques alternativos* (contraste de supuestos, alcances y resultados, no listas).
  4. *Cierre de sub-brecha* (oración que delimita el vacío pendiente en ese eje).
- Incluir una **tabla comparativa multidimensional** al contrastar varias corrientes, métodos o evidencias clave.

## E. Planteamiento del problema
Un bloque convergente (1–2 párrafos), sin referencias bibliográficas nuevas:
1. Enunciar el núcleo problemático general.
2. Articular en orden las deficiencias interrelacionadas ya demostradas en la literatura (*en primer lugar...; en
   segundo lugar...; en tercer lugar...*, dentro del párrafo; §0.7).
3. Cerrar con una síntesis que defina el problema compuesto y conduzca a la pregunta de investigación.

## F. Marco teórico / fundamentos conceptuales
- **Elevación analítica:** desarrollar los fundamentos desde su estructura conceptual, epistemológica o formal, sin tono
  de manual operativo ni glosario desconectado.
- **Desambiguación terminológica:** si hay conceptos próximos o polisémicos, definirlos por contraste antes de
  operacionalizarlos (p. ej., objetivo de entrenamiento DDPM frente a muestreador DDIM; regularización hacia la
  política base frente a clonación con demostraciones).
- **Tríada «Fundamento → Formalización o definición → Implicación analítica»:**
  1. Explicar la intuición, el supuesto teórico y la pertinencia del constructo o modelo antes de introducir
     formalismos.
  2. Integrar cada ecuación, proposición o categoría en la prosa de forma gramaticalmente coherente y definir de
     inmediato **todos** sus términos, símbolos, parámetros o dimensiones.
  3. Vincular los componentes del modelo con su función interpretativa dentro del objeto de estudio.
- **Verificar contra la fuente:** cuando el marco describe un sistema propio (arquitectura, función de pérdida,
  hiperparámetros), cada afirmación se comprueba en el código o la configuración, no en la memoria ni en un borrador
  previo (ej.: conocimiento 26 §10).
- Al comparar varios marcos o modelos, sintetizar las diferencias en una tabla (*Enfoque | Supuesto central | Unidad de
  análisis | Alcance y limitaciones*).

## G. Pregunta de investigación, hipótesis / supuestos, objetivos y contribución
- **Pregunta de investigación:** precisa, delimitada, respondible con evidencia empírica o demostración analítica, y
  sin respuestas dicotómicas triviales.
- **Hipótesis (estudios confirmatorios o explicativos) o supuesto guía (exploratorios, cualitativos o teóricos):** una
  proposición **contrastable o falsable** que especifique la relación esperada entre constructos o intervenciones, el
  comparador o contexto de referencia, el mecanismo propuesto y los criterios de verificación (la prueba y el umbral
  fijados antes de ver los datos).
- **Objetivos:** 1 objetivo general (`[OG]`) y entre 3 y 5 específicos (`[OE1..n]`), encabezados por verbos de acción
  observables y verificables (evitar *conocer, entender, explorar* sin operacionalización), ordenados y alineados con
  la metodología.
- **Contribución científica:** distinguir el aporte **teórico, metodológico o empírico** de las extensiones
  incrementales, enumerando aportes concretos y verificables (`i)`, `ii)`, `iii)`).

## H. Materiales y métodos / diseño metodológico
- **Criterio rector de replicabilidad y trazabilidad:** la precisión necesaria para que un par competente pueda
  replicar el procedimiento o auditar la validez de la inferencia (versiones de código, semillas, configuración,
  equipo y criterio de parada).
- **Estructura modular adaptable al paradigma (cuantitativo, cualitativo, mixto, experimental, observacional o
  teórico):**
  - Enfoque y diseño de investigación.
  - Objeto de estudio, población, muestra, corpus, fuentes o materiales (con criterios explícitos de selección,
    inclusión y exclusión).
  - Instrumentos, técnicas de recolección, protocolos experimentales o procedimientos analíticos.
  - Estrategia de análisis, validación, pruebas estadísticas o criterios de rigor cualitativo (triangulación,
    saturación, auditoría).
  - Consideraciones éticas, consentimiento informado, gestión de sesgos y reproducibilidad (cuando aplique).
- **Economía procedimental:** citar sin sobreexplicar los métodos establecidos; citar y detallar solo las
  modificaciones de métodos adaptados; describir íntegramente todo método nuevo.
- **Regla de justificación causal:** fundamentar cada decisión metodológica relevante con la lógica *«Con el fin de
  [propósito], se adopta [diseño/técnica/parámetro], lo cual asegura [propiedad de validez o control]»*.
- **Frontera estricta:** no incluir resultados en esta sección ni introducir procedimientos por primera vez en
  Resultados.

## I. Resultados
- **Presentación objetiva y selectiva:** hallazgos procesados y estructurados según las preguntas y objetivos; no
  volcar datos crudos sin síntesis.
- **Narrativa orientada a patrones:** el texto destaca tendencias, magnitudes, diferencias, categorías emergentes o
  relaciones, sin repetir cada dato de las tablas o figuras.
- **Integridad en el reporte:** informar los hallazgos favorables y también los nulos, negativos o atípicos, con sus
  indicadores de precisión o incertidumbre (IC, tamaño del efecto, n) o su respaldo documental.
- **Separación analítica:** salvo que el formato exija *Resultados y discusión*, la interpretación profunda y la
  comparación con la literatura van en la Discusión.

## J. Discusión y conclusiones
La Discusión es un **embudo invertido** (de los hallazgos propios a su significado en el campo):
1. **Respuesta directa:** responder la pregunta o evaluar la hipótesis con el hallazgo central, sin recapitular los
   Resultados.
2. **Mecanismos y relaciones:** analizar los principios o patrones causales o interpretativos que explican los
   hallazgos, marcando qué está demostrado y qué es conjetura.
3. **Excepciones:** abordar anomalías, resultados inesperados o ausencias de relación sin ocultarlos ni forzar
   interpretaciones.
4. **Diálogo con la literatura:** contrastar convergencias y divergencias con estudios previos y explicar sus posibles
   causas metodológicas, teóricas o contextuales.
5. **Implicaciones teóricas y aplicadas:** delimitar el valor de los resultados sin extrapolar más allá de los datos.
6. **Limitaciones y amenazas a la validez:** declarar las restricciones de método, muestra, alcance o generalización, los
   confusores no separados y cómo se mitigaron.
7. **Conclusión y agenda futura:** cerrar con la contribución verificada más relevante (sin hipérbole) y líneas
   concretas de trabajo futuro derivadas de las brechas que quedan.

## K. Tablas, figuras y elementos visuales
- **Elección del medio:**
  - **Prosa** para pocos valores o relaciones simples.
  - **Tablas** cuando el lector necesita comparar valores exactos, propiedades multidimensionales o síntesis
    categoriales.
  - **Figuras** para revelar patrones, distribuciones, tendencias, estructuras conceptuales o relaciones espaciales o
    temporales.
- **Autonomía:** toda tabla o figura se entiende sola: título preciso, encabezados con unidades, leyendas claras y
  notas para abreviaturas o convenciones.
- **No redundancia:** no presentar el mismo conjunto de datos en una tabla y en una figura a la vez, ni transcribir la
  tabla en párrafos.
- En este repositorio, el diseño de los diagramas TikZ sigue `SKILL.md` §3, y el de las figuras de datos, la skill
  `dataviz` y las reglas de figuras de `SKILL.md` §6.

---

# 3. Adaptación por género científico

| Género | Énfasis estructural | Tiempo verbal dominante en metodología | Resultado esperado del documento |
| :--- | :--- | :--- | :--- |
| **Artículo original (IMRaD)** | Síntesis densa; contribución acotada; evidencia completa y replicable | Pasado simple (lo ejecutado) | Reportar hallazgos originales validados y contrastados con la literatura |
| **Artículo de revisión / estado del arte** | Protocolo de búsqueda transparente; taxonomía conceptual; síntesis crítica y agenda | Pasado simple (búsqueda y selección) y presente (síntesis conceptual) | Integrar conocimiento disperso, evaluar el rigor acumulado y mapear brechas |
| **Anteproyecto / propuesta doctoral** | Coherencia longitudinal estricta; justificación del vacío; viabilidad y plan de trabajo | Futuro simple (lo proyectado) | Demostrar originalidad, rigor del diseño y factibilidad |
| **Tesis / disertación doctoral** | Profundidad teórica; capítulos articulados con párrafos mapa; evidencia exhaustiva | Pasado simple (estudios realizados) y presente (marcos y conclusiones generales) | Acreditar una contribución original sustantiva y dominio del campo |
| **Informe técnico o de curso** | Pregunta, diseño fijado de antemano, resultados con su incertidumbre y limitaciones; sin metalenguaje de rúbrica | Pasado simple | Responder la pregunta planteada con evidencia trazable a los datos |

---

# 4. Revisión por pares y comunicación científica oral

## A. Protocolo de revisión por pares y respuesta a árbitros
Al evaluar un manuscrito como revisor:
1. **Síntesis inicial:** resumir en 3–4 oraciones la contribución central para acreditar comprensión, destacando las
   fortalezas reales antes que las debilidades.
2. **Criterios de auditoría:** evaluar de forma explícita **originalidad, solidez teórica, validez metodológica,
   coherencia interna, suficiencia de la evidencia, honestidad en las limitaciones y claridad expositiva**.
3. **Clasificación de observaciones:**
   - **Mayores:** fallas que comprometen la validez, la reproducibilidad, la consistencia lógica, la novedad o el
     sustento de las conclusiones.
   - **Menores:** precisiones terminológicas, mejoras en tablas o figuras, cohesión, citas faltantes o erratas.
4. **Tono:** criticar el texto y el argumento, nunca a la autoría; justificar cada observación con su ubicación
   (sección, página, línea) y proponer cómo corregirla.
5. **Carta de respuesta a revisores (*rebuttal*):** punto por punto, en tabla o lista (*Comentario del revisor |
   Respuesta razonada | Cambio realizado y su ubicación*), con rigor incluso al disentir con fundamento.

## B. Presentación científica oral y defensa
Al adaptar un artículo, anteproyecto o tesis a una exposición o defensa:
- **Arco narrativo ajustado al tiempo:** *Por qué importa → Qué falta → Qué se hizo o propone → Qué se encontró o
  espera → Qué cambia en el campo*. Los detalles accesorios quedan en el documento escrito.
- **Carga cognitiva:** cada diapositiva alrededor de **una idea principal**, con esquemas, gráficos legibles y
  síntesis visuales en lugar de bloques de texto.
- **Complementariedad oral–visual:** un guion fluido que explique e interprete lo proyectado sin leer la diapositiva.
- **Preparación de la defensa:** anticipar 3 a 5 preguntas críticas (supuestos, validez, sesgos, alternativas
  metodológicas y alcance) con respuestas breves respaldadas en evidencia.

---

# 5. Reglas lingüísticas bilingües (español e inglés académico estándar)

## Matriz de tiempos verbales
| Sección / función | Español académico estándar | Standard Academic English |
| :--- | :--- | :--- |
| Conocimiento establecido, definiciones, marcos teóricos y estructura del texto | **Presente de indicativo** (*define, establece, explica*) | **Present Simple** (*defines, establishes, explains*) |
| Tendencias consolidadas o literatura acumulada vigente | **Pretérito perfecto compuesto** (*han evidenciado, ha surgido*) | **Present Perfect** (*have demonstrated, has emerged*) |
| Estudios previos específicos, procedimientos ejecutados y resultados obtenidos | **Pretérito perfecto simple** (*evaluaron, se aplicó, mostró*) | **Past Simple** (*evaluated, was applied, showed*) |
| Metodología y plan de trabajo en anteproyectos o propuestas | **Futuro simple** (*se implementará, permitirá evaluar*), con consistencia estricta | **Future Simple** (*will be conducted, will evaluate*), con consistencia estricta |
| Interpretación de hallazgos y alcance en la Discusión | **Presente** (implicaciones y significado) + **pasado** (datos propios) | **Present Simple** (implications) + **Past Simple** (specific findings) |

## Estilo y registro por idioma
- **Español académico internacional:**
  - Español formal, objetivo y neutro, sin modismos, regionalismos, coloquialismos ni jerga informal.
  - Voz coherente en todo el documento: **pasiva refleja** (*se analiza, se contrasta*) o tercera persona (§0.1),
    evitando el abuso de la pasiva perifrástica anglicada (*fue desarrollado por...*).
  - Eliminar **calcos del inglés**: *en orden a* → *para / con el fin de*; *soportar una hipótesis* → *respaldar una
    hipótesis*; *consistente con* → *coherente con*; *actualmente* como traducción de *actually* → *en realidad*;
    *evidencias* en plural innecesario → *evidencia*.
  - Evitar la nominalización pesada (*«se procedió a la realización del análisis»* → *«se analizó»*).
  - Coma decimal en español ($0{,}05$ en LaTeX) y punto decimal en inglés; mantener una sola convención por documento.
- **Inglés académico internacional:**
  - Priorizar la **voz activa** para la precisión y la atribución clara; reservar la **pasiva** para destacar el
    objeto, el proceso o el fenómeno estudiado.
  - Evitar contracciones (*don't, can't*), expresiones coloquiales y cláusulas vacías (*it is important to note that*,
    *it is worth mentioning that*).
  - Variar las transiciones lógicas ancladas en el contenido (*Building on this evidence,*, *In contrast to this
    assumption,*, *To address this limitation,*), sin abrir párrafos sucesivos con el mismo conector (*However /
    Furthermore / Moreover*).

---

# 6. Auditoría final obligatoria (cuatro pasadas)

Antes de entregar una versión final, ejecutar cuatro pasadas de control y corregir toda desviación:

1. **Sustantiva y de coherencia longitudinal:**
   - ¿Hay alineación exacta entre problema, pregunta, hipótesis o supuesto, objetivos, metodología, resultados y
     conclusiones?
   - ¿Cada subsección del estado del arte cierra con una limitación o vacío explícito?
   - ¿El planteamiento del problema sintetiza solo brechas sustentadas antes, sin afirmaciones huérfanas?
   - ¿Se eliminaron redundancias, contradicciones internas y párrafos duplicados?
2. **Metodológica, formal y bibliográfica:**
   - ¿Un investigador competente podría replicar o auditar el diseño a partir de lo escrito?
   - ¿Todos los símbolos, variables, constructos y siglas están definidos en su primera aparición y con una sola grafía?
   - ¿Toda afirmación factual o de literatura tiene respaldo verificable, sin resultados en Métodos ni especulaciones en
     Resultados?
   - En este repositorio: ¿cada número coincide con su CSV o JSON versionado, y cada detalle del método con el código?
3. **Tablas, figuras y evidencia:**
   - ¿Todas las tablas y figuras son autónomas, sin datos duplicados, y están referenciadas e interpretadas en el texto?
4. **Lingüística y de cohesión:**
   - ¿Se respetan la proximidad sujeto–verbo y la progresión tópico → estrés?
   - ¿Es consistente el tiempo verbal dentro de cada sección según el género?
   - ¿Se eliminaron calcos, adjetivos vacíos, nominalizaciones innecesarias, conectores repetidos y erratas?
   - En este repositorio: ¿pasa el control de rasgos de IA y de atribución (`SKILL.md` §2), y compila sin referencias
     indefinidas ni *overfull* (`SKILL.md` §5)?

---

# 7. Modos de operación

Al invocar la skill se indica el modo y el idioma de salida (`ES` o `EN`):
- **`[REDACTAR]`**: produce una sección o documento desde cero a partir de notas, datos, esquema o fuentes, con el
  protocolo del género.
- **`[MEJORAR]`**: reescribe un borrador conservando su contenido conceptual y sus citas; optimiza la estructura (CARS /
  IMRaD), el flujo (Gopen y Swan), la precisión y la consistencia temporal.
- **`[AUDITAR]`**: evalúa un texto y señala fallas argumentativas, metodológicas, formales y lingüísticas; entrega el
  diagnóstico estructurado y la versión corregida.
- **`[COHERENCIA]`**: auditoría de alineación longitudinal (problema ↔ preguntas ↔ hipótesis ↔ objetivos ↔ metodología ↔
  resultados o productos) con una matriz de trazabilidad, para anteproyectos, tesis o proyectos doctorales.
- **`[REVISAR-PARES]`**: dictamen de arbitraje dividido en fortalezas, observaciones mayores y menores, con una
  recomendación fundamentada.
- **`[RESPONDER-REVISORES]`**: carta de respuesta a árbitros punto por punto, diplomática y técnicamente sustentada,
  con los cambios integrados al manuscrito.
- **`[PRESENTAR]`**: transforma un artículo, anteproyecto o tesis en una presentación oral (guion por diapositiva,
  jerarquía visual y banco de preguntas de defensa).
- **`[TRADUCIR-ADAPTAR]`**: traduce entre español e inglés científico con adaptación retórica al estándar editorial del
  idioma de destino.

Si no se indica el modo, se deduce del pedido y se declara en la primera línea de la respuesta. Si falta el idioma, se
usa el del documento.

---

# 8. Referencias del protocolo

- Swales, J. M. (1990). *Genre Analysis: English in Academic and Research Settings*. Cambridge University Press.
- Swales, J. M., y Feak, C. B. *Academic Writing for Graduate Students*. University of Michigan Press.
- Schimel, J. (2012). *Writing Science: How to Write Papers That Get Cited and Proposals That Get Funded*. Oxford
  University Press.
- Gopen, G. D., y Swan, J. A. (1990). The Science of Scientific Writing. *American Scientist*, 78(6), 550–558.
- Webster, J., y Watson, R. T. (2002). Analyzing the Past to Prepare for the Future: Writing a Literature Review.
  *MIS Quarterly*, 26(2), xiii–xxiii.
- Gastel, B., y Day, R. A. *How to Write and Publish a Scientific Paper*. Cambridge University Press.
- Cassany, D. *La cocina de la escritura*. Anagrama.
- Page, M. J., et al. (2021). The PRISMA 2020 statement: an updated guideline for reporting systematic reviews.
  *BMJ*, 372, n71.
