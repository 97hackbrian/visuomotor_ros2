# Recolector: la jaula rehecha como lámina (2026-12-31)

El usuario sospechó que el escaneo del recolector no había salido bien. Las fotos estaban bien; fallaba la reconstrucción. El tallado por siluetas (`tools/scan/refine/casco.py`) exige que
casi todas las fotos coincidan en cada punto, y dejaba barras cortadas (donde un reflejo de las lámparas borraba el plástico) y astillas (donde ninguna foto veía el fondo a través).

## Método (`tools/scan/refine/lamina_jaula.py`, 45 s en la portátil)

La jaula es una lámina de plástico de espesor constante con ventanas, así que se busca eso y no un volumen cualquiera:

1. perfil (cilindro y cúpula) y relieve sobre él, con un ajuste robusto de la superficie de `casco.py`; los dientes salen derechos;
2. **votos:** qué fracción de las fotos ve cada punto de la lámina como fondo. Una ventana la ven muchas (27 % en promedio) y una barra casi ninguna (1 %), así que el corte (7 %) separa
   bien y un reflejo aislado ya no borra una barra;
3. la pieza es simétrica: el plano se busca en los propios votos (diferencia 0,043 contra 0,111 de los demás ángulos) y cada punto se promedia con su espejo;
4. el relieve se afina por paralaje, hasta que los bordes coinciden en todas las fotos (correcciones de ±0,8 mm);
5. el cuello, el gancho y el seguro lateral siguen siendo los de `casco.py`. La punta de la corona se midió en un corte por el plano de simetría: queda 2 mm hacia adentro.

Espesor elegido por las fotos: 2,6 mm.

## Resultado

| Modelo | Parecido con las 26 fotos aparte (intersección sobre unión) | Contorno |
|---|---|---|
| `refinado_v2` (tallado) | 90,8 % | +0,10 mm |
| **`refinado_v3` (lámina)** | **91,6 %** | +0,09 mm |

La mejora en el número es chica porque casi toda la silueta ya coincidía. A la vista es otra pieza: sin barras cortadas ni astillas, con las ventanas parejas. El punto de sujeción es el mismo
que marcó el usuario, pasado al marco nuevo (0,23° y 1,3 mm de diferencia entre marcos), y el cuello no cambia (38 mm entre los dedos).

La textura se rehízo con las mismas fotos. `limpiar_color.py` le quita el fondo que se coló en las barras delgadas (1,1 % de la superficie), menos en el cuello, donde hay tornillos de metal.

## Rehacer

```bash
D=datasets/scans/recolector; R="docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -v $PWD:/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B"
$R tools/scan/refine/lamina_jaula.py $D --out $D/malla_lamina.ply
bash tools/scan/refine/run_refine.sh $D --malla $D/malla_lamina.ply --out $D/refinado_v3
$R tools/scan/refine/poner_sujecion.py $D/refinado_v3 --centro -0.08291 -0.00598 0.04116 --cierre-deg -89.19 --mira -0.00126 0.08719 -0.99619   # 6° del frente de la boca: libra el gancho (agarres, §8)
$R tools/scan/refine/colision.py $D/refinado_v3 --caras 40000
$R tools/scan/refine/limpiar_color.py $D/refinado_v3 --herramienta recolector --respetar-mm 14
```

Después, las posiciones en que descansa (`tools/sim/celda_xarm5/asentar_herramienta.py`) y `agregar_herramienta.sh`.

## Otras vías que se probaron

- **Gaussian splat (escritorio, las cinco herramientas):** no mejora la forma (ensancha las partes delgadas: 127 mm contra 94 en la jaula) y su ventaja de color es el brillo, que en la celda
  da otra luz. Queda como referencia. Encontró que `splat.py` no pasaba la profundidad a la cámara de color; corregido.
- **Hunyuan3D:** su licencia no permite usar lo que genera para entrenar otros modelos. Descartado.
- **TRELLIS (MIT, pedido por el usuario): no supera a esta lámina** (`../2026-12-31_trellis_recolector/`). Con solo tres fotos inventa barras y proporciones (parecido de 0,19 a 0,67). Partiendo
  de la lámina, la copia y la suaviza (0,872 a 0,876 contra 0,888). Se queda `refinado_v3` y no se siguió con las otras herramientas.

## Comprobación independiente (escritorio, otras 53 fotos aparte y otra medida)

| | `refinado_v2` | `refinado_v3` | Fotos en que gana v3 |
|---|---|---|---|
| Parecido de la silueta (mediana) | 0,874 | **0,889** | 44 de 53 |
| Color en la zona común (PSNR, dB) | 22,12 | **22,55** | 51 de 53 |
