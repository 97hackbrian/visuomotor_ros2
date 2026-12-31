#!/usr/bin/env python3
"""La foto real y el modelo terminado, uno al lado del otro y desde la misma cámara: la forma más directa de ver qué quedó mal en un escaneo.

    R="docker run --rm -u 1000:1000 -e HOME=/tmp -v $PWD:/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B"
    $R tools/scan/refine/foto_vs_modelo.py candidatas datasets/scans/hoz/refinado_v2 SALIDA            # hoja con hasta 12 fotos numeradas
    $R tools/scan/refine/foto_vs_modelo.py exportar   datasets/scans/hoz/refinado_v2 SALIDA --fotos 2,9
    (en Isaac) ./python.sh render_fotos_isaac.py SALIDA/vistas.json SALIDA [--modelos CARPETA]         # render_<herramienta>_<n>.png
    $R tools/scan/refine/foto_vs_modelo.py hoja SALIDA --out lamina.jpg

``candidatas`` busca, por cada lado y cada sexto de vuelta, la foto en que la herramienta entera se ve más grande. ``exportar`` recorta las elegidas (sin la distorsión del
lente y con el color corregido, como las usa refine.py) y agrega su cámara a ``vistas.json``; se llama una vez por herramienta. Las fotos son privadas: no van a git.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
LADO = 1000                                                                # px de cada foto exportada
NOMBRES = {"tijera_poda": "Tijera de poda", "tijera_fruta": "Tijera de fruta", "recolector": "Recolector", "rociador": "Rociador", "hoz": "Hoz"}


def abrir(refinado):
    """Las pasadas del modelo (con su corrección de color) y los puntos de la malla en el marco de la herramienta."""
    import open3d as o3d
    from refine import Pasada
    rep, marcos, pasadas = json.loads((refinado / "refinado.json").read_text()), json.loads((refinado / "marcos.json").read_text()), {}
    for r in rep.get("rutas_pasadas") or rep["pasadas"]:
        p = Pasada(refinado.parent / Path(r).name, False)
        color = refinado / f"color_{p.d.name}.npy"
        p.mapa_color = np.load(color).astype(np.float32) if color.exists() else None
        p.T_tool = np.array(marcos["T_herramienta_tableroA"]) @ np.array(marcos[f"T_tableroA_{p.d.name}"])
        pasadas[p.d.name] = p
    return pasadas, np.asarray(o3d.io.read_triangle_mesh(str(refinado / "malla.ply")).vertices)


def candidatas(refinado, out):
    pasadas, V = abrir(refinado)
    P, todas = V[::40], []
    for p in pasadas.values():
        k = p.Kc
        for f in p.frames:
            if f.get("error_px", 0) > 0.8 or f.get("avance_mm", 0) > 0.6:
                continue
            T = p.T_tool @ np.array(f["T_board_cam"])                       # cámara -> herramienta
            q = (P - T[:3, 3]) @ T[:3, :3]
            u = q[:, :2] / q[:, 2:] * [k["fx"], k["fy"]] + [k["cx"], k["cy"]]
            lo, hi = u.min(0), u.max(0)
            if lo.min() < 30 or hi[0] > k["w"] - 30 or hi[1] > k["h"] - 30:
                continue
            c = T[:3, 3] - P.mean(0)
            todas.append({"pasada": p.d.name, "foto": int(f["i"]), "T": T.tolist(), "caja": [*map(float, lo), *map(float, hi)], "px": float(max(hi - lo)),
                          "elevacion_deg": float(np.degrees(np.arcsin(c[2] / np.linalg.norm(c)))), "acimut_deg": float(np.degrees(np.arctan2(c[1], c[0])))})
    elegidas = []
    for lado in (1, -1):
        for a in range(-180, 180, 60):
            grupo = [c for c in todas if c["elevacion_deg"] * lado > 25 and abs(c["elevacion_deg"]) < 80 and a <= c["acimut_deg"] < a + 60]
            if grupo:
                elegidas.append(max(grupo, key=lambda c: c["px"]))

    def mini(nc):
        n, c = nc
        im = pasadas[c["pasada"]].color(c["foto"])
        x, y, a = recorte(c["caja"], im.shape)
        im = cv2.resize(im[y:y + a, x:x + a], (430, 430), interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"{n}: {c['elevacion_deg']:.0f}/{c['acimut_deg']:.0f}", (8, 26), 0, 0.8, (0, 0, 255), 2)
        return im
    with ThreadPoolExecutor(4) as ex:
        ims = list(ex.map(mini, enumerate(elegidas)))
    ims += [np.full((430, 430, 3), 255, np.uint8)] * (-len(ims) % 6)
    tool = refinado.parent.name
    cv2.imwrite(str(out / f"candidatas_{tool}.jpg"), np.vstack([np.hstack(ims[i:i + 6]) for i in range(0, len(ims), 6)]))
    (out / f"candidatas_{tool}.json").write_text(json.dumps(elegidas))
    print(f"{tool}: {len(todas)} fotos con la herramienta entera; {len(elegidas)} candidatas en {out / f'candidatas_{tool}.jpg'}")


def recorte(caja, forma):
    """Cuadrado con 6 % de margen alrededor de la herramienta: esquina y lado."""
    x0, y0, x1, y1 = map(int, caja)
    a = min(int(max(x1 - x0, y1 - y0) * 1.12), *forma[:2])
    return min(max((x0 + x1) // 2 - a // 2, 0), forma[1] - a), min(max((y0 + y1) // 2 - a // 2, 0), forma[0] - a), a


def exportar(refinado, out, fotos):
    tool, vistas = refinado.parent.name, out / "vistas.json"
    pasadas, V = abrir(refinado)
    todas, lista = json.loads((out / f"candidatas_{tool}.json").read_text()), json.loads(vistas.read_text()) if vistas.exists() else []
    lista = [v for v in lista if v["herramienta"] != tool]
    for j, n in enumerate(fotos):
        c, p = todas[n], pasadas[todas[n]["pasada"]]
        im = p.color(c["foto"])
        x, y, a = recorte(c["caja"], im.shape)
        s, k = LADO / a, p.Kc
        cv2.imwrite(str(out / f"foto_{tool}_{j}.png"), cv2.resize(im[y:y + a, x:x + a], (LADO, LADO), interpolation=cv2.INTER_AREA if a > LADO else cv2.INTER_CUBIC))
        lista.append({"nombre": f"{tool}_{j}", "herramienta": tool, "modelo": str(refinado / "modelo.usda"), "tamano": [LADO, LADO], "T": c["T"], "z_m": [float(V[:, 2].min()), float(V[:, 2].max())],
                      "K": [k["fx"] * s, k["fy"] * s, (k["cx"] - x + 0.5) * s - 0.5, (k["cy"] - y + 0.5) * s - 0.5], "elevacion_deg": c["elevacion_deg"], "pasada": c["pasada"], "foto": c["foto"]})
    vistas.write_text(json.dumps(lista, indent=1))
    print(f"{tool}: {len(fotos)} fotos; {len(lista)} vistas en {vistas}")


def hoja(out, destino):
    from PIL import Image, ImageDraw, ImageFont
    lista, n, g, izq, top = json.loads((out / "vistas.json").read_text()), 470, 8, 64, 66
    tools = list(dict.fromkeys(v["herramienta"] for v in lista))
    filas = {t: [v["nombre"] for v in lista if v["herramienta"] == t] for t in tools}
    pares = max(map(len, filas.values()))
    letra = lambda s: ImageFont.load_default(s)                             # noqa: E731
    I = Image.new("RGB", (izq + 2 * pares * (n + g) + 18 * (pares - 1), top + len(tools) * (n + g)), (255, 255, 255))
    d = ImageDraw.Draw(I)
    for r, t in enumerate(tools):
        y, eti = top + r * (n + g), Image.new("RGB", (n, izq - 8), (255, 255, 255))
        ImageDraw.Draw(eti).text((n / 2, (izq - 8) / 2), NOMBRES.get(t, t), font=letra(32), fill=(20, 20, 20), anchor="mm")
        I.paste(eti.rotate(90, expand=True), (2, y))
        for q in range(pares):
            for m, (pre, titulo) in enumerate((("foto", "Foto real"), ("render", "Isaac Sim"))):
                x = izq + (2 * q + m) * (n + g) + 18 * q
                if r == 0:
                    d.text((x + n / 2, 34), titulo, font=letra(32), fill=(20, 20, 20) if m == 0 else (20, 90, 160), anchor="mm")
                if q < len(filas[t]):
                    I.paste(Image.open(out / f"{pre}_{filas[t][q]}.png").convert("RGB").resize((n, n), Image.LANCZOS), (x, y))
    I.save(destino, quality=93)
    print("escrito", destino, I.size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = ap.add_subparsers(dest="modo", required=True)
    for m in ("candidatas", "exportar"):
        q = s.add_parser(m)
        q.add_argument("refinado", type=Path)
        q.add_argument("salida", type=Path)
    q.add_argument("--fotos", required=True, help="números de la hoja de candidatas: 2,9")
    q = s.add_parser("hoja")
    q.add_argument("salida", type=Path)
    q.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.modo == "hoja":
        hoja(a.salida, a.out)
    else:
        a.salida.mkdir(parents=True, exist_ok=True)
        candidatas(a.refinado, a.salida) if a.modo == "candidatas" else exportar(a.refinado, a.salida, [int(v) for v in a.fotos.split(",")])
