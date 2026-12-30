# Escaneo de las cinco herramientas reales (2026-12-30, portátil, D435i)

Primera sesión con la cámara y el usuario: de las herramientas del laboratorio a la celda simulada, en una tarde. Los crudos, las mallas y las texturas quedan en
`datasets/scans/<herramienta>/` (fuera de git). Los programas y los parámetros por herramienta están en `tools/scan/` (`capture/herramientas.yaml`).

## Resultado

| Herramienta | Fotos usadas | Cómo se obtuvo la forma | Modelo (mm) | Calibre del usuario (mm) |
|---|---|---|---|---|
| Tijera de poda roja | 546 (4 pasadas) | profundidad por caras (`caras.py`) | 183 × 143 × 20 | 200 × 140 × 18; hoja negra 2,54 y clara 7,40 |
| Tijera naranja | 704 (2) | profundidad por caras | 179 × 137 × 20 (con la correa) | 175 × 115 × 16, hoja 2 |
| Recolector | 554 (2) | siluetas (`casco.py`) | 205 × 98 × 84 | 205 × 100 × 75 |
| Rociador | 424 (1, parado) | profundidad, sólido cerrado (`caras.py`) | 259 × 229 × 123 | 250 × 230 × 125 |
| Hoz | 556 (2) | chapa de 2 mm y mango de 25 mm (`lamina_mango.py`) | 308 × 184 | 305 × 190 × 25, hoja 2 |

- **Los 200 mm de la tijera roja** son la diagonal: entre las dos puntas más alejadas del modelo hay 206 mm.
- **Los 250 mm del rociador** no incluyen el relieve de arriba. La altura del modelo se comprobó con 206 detalles ubicados solo con las fotos: −0,01 mm de mediana.
- **Error de las poses** de la cámara, en esquinas del tablero que no se usaron para ajustar: 0,38 a 0,53 píxeles.
- **Unión de las dos caras,** diferencia entre dos mitades de las fotos: 0,6 a 1,0 mm.

## Qué se aprendió de la cámara real

1. **La hoja del tablero no es plana y el lente no es el de fábrica.** El papel se ondula ±2 mm sobre el mantel; la D435i dice no tener distorsión y tiene k1 = +0,11.
   Ajustando la hoja, el lente y el avance de la cámara durante la lectura, el error bajó de 1,95 a 0,45 píxeles (`board_fit.py`).
2. **La cámara de profundidad está corrida respecto de la de color:** unos 0,6° y 2 mm sobre los datos de fábrica, igual en todas las pasadas (`depth_color.py`).
3. **Cada material se ve hundido de distinta forma:** 1,8 mm el plástico rojo brillante, 1,1 el naranja y 0,6–0,8 el metal. Se midió con el borde de los mangos según el
   ángulo de la foto y con `comprobar_puntos.py`, y se corrige por color (`hundido_mm`).
4. **Una hoja delgada desaparece** si las dos caras se funden juntas: las tomas de un lado cancelan las del otro. Se funde cada cara aparte.
5. **La pieza de unión no es de fiar si va con masilla:** giró 5,5° al dar vuelta la tijera roja. La unión sale de la herramienta misma: silueta de los mangos, o contorno y
   espesor constante en la hoz (`unir_plana.py`).
6. **La jaula del recolector sale mejor de las siluetas que de la profundidad.** Una barra que apoyaba en el rollo de cinta se dobló 4 mm: cada pasada pesa menos cerca de su
   apoyo. La tolerancia y el margen se eligen con fotos que no se usan para construir.
7. **La hoz quedó mejor que las demás porque no es una medición cruda** (idea del usuario): la forma son una chapa y un cilindro con el espesor del calibre, y la cámara pone
   el contorno y el color. La misma idea emparejó el contorno de las tijeras.
8. **Las texturas perdían la mitad de los triángulos:** xatlas descarta los de área menor que 1e-7 y las mallas estaban en metros. Se le pasan en milímetros.

## El punto de sujeción

El usuario lo marcó con dos clics sobre cada modelo (`run_capture.sh agarre`). Dos cambios después de probarlo en la simulación:

- **Tijeras.** Cruzando los dos mangos (73–76 mm), como los marcó el usuario, la garra está casi abierta del todo y las puntas quedan más arriba:

  | Agarre | Altura mínima de la brida | Cierres que aguantaron |
  |---|---|---|
  | dos mangos | 0,205 m (el límite de hoy; la meta da 0,205) | 1 de 23 |
  | dos mangos | 0,200 m | 8 de 9 |
  | dos mangos | 0,197 m (cerrada sin nada, toca la mesa) | 12 de 12 |
  | por el eje (63 mm) | 0,205 m | 0 de 12 |
  | un solo mango (15–17 mm) | 0,205 m | 21 de 21 (18 en los dos elegidos y 3 en otro) |

  Con dos mangos la garra solo tiene 6 mm de margen a cada lado; con uno, 36. Mientras el usuario decide, el mundo tiene un solo mango. Su marca está en `sujecion_dos_mangos.json`.
- **Rociador: garra perpendicular al tubo del mango** (pedido del usuario), que está a 19,4° de la vertical. El xArm5 solo se inclina en su propio plano, así que el mango
  tiene que mirar al robot. Con hasta 35° de giro la garra llegaba en diagonal (usuario: «de un costado»): quedó en 5°.

En todas, las hojas quedan adelante (arriba en la imagen de la muñeca), como en las demostraciones reales.

## Repetir

```bash
tools/scan/capture/run_capture.sh check datasets/scans/<h>                                # poses, lente y cámaras de cada pasada
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/scan/capture/join_silhouettes.py datasets/scans/<h>        # hoz: tools/scan/refine/unir_plana.py
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/scan/refine/caras.py datasets/scans/<h>                    # recolector: casco.py; hoz: lamina_mango.py; rociador: --voxel 0.0008
tools/scan/refine/run_refine.sh datasets/scans/<h> --malla datasets/scans/<h>/malla_caras.ply --out datasets/scans/<h>/refinado   # textura y USD
tools/scan/capture/run_capture.sh agarre datasets/scans/<h>/refinado                      # punto de sujeción
tools/sim/celda_xarm5/agregar_herramienta.sh <h>=datasets/scans/<h>/refinado              # a la celda
```

## Lo que falta

- Peso de las cinco (no hay balanza). Estimados con el volumen del modelo y el material: 240, 130, 130, 600 (vacío) y 170 g.
- Rociador: la parte de abajo del pico y del mango, que ninguna foto vio (unas 25 fotos acostado, opcional).
