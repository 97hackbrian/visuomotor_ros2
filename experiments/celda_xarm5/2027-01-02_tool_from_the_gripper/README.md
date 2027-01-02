# ¿Qué puntos 3D son de la herramienta pedida, sin conocer su posición? (2027-01-02)

**Pregunta del usuario:** la ayuda 3D del modelo se entrena con los puntos de la herramienta pedida, y en simulación se sabe dónde está. En una demostración real nueva no se sabe. ¿Cómo se hace?

**Respuesta: la posición la da la propia demostración.** Al terminar, la garra está sobre la herramienta pedida, y los encoders dicen dónde está la garra. Como la herramienta no se movió antes, esa posición vale para todas las
imágenes anteriores.

## Cómo

Sin ningún modelo, solo geometría, y después de grabar:
1. Cada imagen de profundidad pasa a puntos 3D en el marco del robot.
2. La mesa es la altura que más se ve al inicio. Lo que sobresale 7 mm o más se junta en un mapa visto desde arriba, con 14 imágenes de la aproximación.
3. Del mapa se toma el grupo que está donde termina la garra. Los otros grupos son las demás herramientas.

## Resultado

100 demostraciones simuladas con las cinco en la mesa, 20 por herramienta. Las posiciones del simulador solo se usan para corregir el examen (`tool_from_the_gripper.py`, 7 segundos; `results.txt`).

| Profundidad | Bien separadas (encuentra > 90 % de sus puntos y mezcla < 5 % de otras) |
|---|---|
| Limpia | 96 de 100 |
| Con el ruido y los huecos medidos en la D435i real (2,1 mm a 0,8 m; conocimiento 22) | 95 de 100 |

- Rociador y recolector, 20 de 20 en los dos casos. Las que fallan son de las tijeras y la hoz: la peor encuentra el 76 % de sus puntos o mezcla un 12 % de otra herramienta que quedó muy cerca.
- Las que fallen se pueden usar igual sin la ayuda 3D: la pérdida ya ignora los cuadros sin respuesta 3D.

## Lo que esto no prueba

- No se ha probado con grabaciones reales: faltan los falsos positivos de la cámara, que no están medidos, y el error de la calibración entre cámara y garra.
- No está integrado en `build_geometry_targets.py`. Hacerlo cuando el usuario vaya a grabar demostraciones reales nuevas, y pedirle que deje unos centímetros entre herramientas.
- Las demostraciones reales que existen no sirven para esto: la cámara estaba en otra posición y la garra no se cerraba.
