# Guion de la presentación grabada (10 minutos, 10 diapositivas)

Una idea por diapositiva. Se habla con las propias palabras; la diapositiva no se lee.

| # | Diapositiva | Tiempo | Qué decir |
|---|---|---|---|
| 1 | Título | 0:20 | Nombre, curso y tema: ajuste fino con refuerzo de una política de difusión que toma una tijera de poda en simulación. |
| 2 | El problema | 1:10 | Una Diffusion Policy aprende a copiar demostraciones y no corrige sus propios errores. DPPO usa PPO sobre la cadena de eliminación de ruido con la recompensa del entorno. La pregunta es si cambia la tasa de éxito, dentro y fuera de la zona de las demostraciones. |
| 3 | Tarea y método | 1:10 | La tarea y la recompensa dispersa: 1 si cumple y 0 si no. Se ajusta la U-Net; el codificador visual está congelado. El crítico es un MLP. La regularización hacia la base no usa demostraciones. El diagrama es el lazo: actor, simulación, búfer y actualización. |
| 4 | Corregir el entorno | 1:10 | El informe de avance no permitía concluir (8/10 frente a 8/10, sin pares discordantes). Se encontraron siete diferencias entre el entorno y el lazo de las demostraciones, se corrigieron y se verificaron reproduciendo ocho demostraciones. Con el entorno corregido la base gana 6 poses y no pierde ninguna (p = 0,031). |
| 5 | Diseño de la evaluación | 1:10 | 300 poses fijadas antes de entrenar, tres niveles, diseño pareado, McNemar exacto con Holm. Se evalúa la última iteración, sin elegir puntos de control con las poses de prueba. |
| 6 | Entrenamiento | 0:50 | 233 iteraciones, 431 episodios, 22,7 h. Una sola corrida. Las curvas son descriptivas porque usan ruido de exploración. |
| 7 | Resultado principal | 1:20 | En ID, 46 frente a 30 de 100: 16 puntos, IC 6,0 a 25,5, Holm p = 0,011. Fuera de la zona no hay evidencia de cambio: 2 frente a 2 en OOD-cerca y 0 en OOD-lejos. |
| 8 | Precisión | 1:00 | La mediana de la distancia mínima baja de 27,9 a 15,0 mm y 54 pasan a 73 los episodios a menos de 3 cm. Si ambos tienen éxito, el contacto es igual (4,1 frente a 4,6 mm): mejora la aproximación, no el agarre. Análisis descriptivo, no previsto. |
| 9 | El confusor de la escena | 1:00 | Después de grabar las demostraciones cambiaron el fondo y la luz. En la escena reconstruida la base completa 25 de 30 y DPPO no la mejora. La ganancia vale para la escena de entrenamiento y no se separó tarea de adaptación. |
| 10 | Conclusiones y limitaciones | 1:00 | Cuatro conclusiones y las limitaciones: una corrida, presupuesto pequeño, escena distinta. Siguiente paso: entrenar en la escena reconstruida o con variaciones de luz y fondo y con varias semillas. |

Total: unos 10 minutos.

## Preguntas probables

1. **¿Por qué no se midió el RMSE de seguimiento ni el error terminal?** No existe una trayectoria de referencia para poses nuevas en lazo cerrado, y el error terminal solo existe en episodios exitosos. Se usó la distancia mínima entre la pinza y el objeto.
2. **¿Se puede decir que DPPO se adaptó a la escena?** Es compatible con los datos, pero no se midió: faltaría entrenar en la escena reconstruida.
3. **¿Por qué no hay mejora fuera de la zona?** De los 145 episodios de entrenamiento en OOD, solo 3 terminaron con éxito; con recompensa dispersa no hay señal que reforzar.
4. **¿Una sola corrida basta?** No: el resultado describe esta corrida, no el método en general.
5. **¿Qué pasó con la simulación que perdió la física?** Se repitieron los 29 episodios afectados sin mirar su resultado, y se reporta como sensibilidad.
