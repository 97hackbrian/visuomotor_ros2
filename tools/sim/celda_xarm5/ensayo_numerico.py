"""Ensaya un experto en miles de posiciones sin abrir Isaac: experto a 20 Hz -> límites del puente a 30 Hz -> caja de control virtual a 120 Hz.

    docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/sim/celda_xarm5/ensayo_numerico.py --alto 0.029 0.133 0.282 0.386 [--experto campo] [-n 200]

``--alto``: altura del punto de sujeción sobre link_base (m). Sin física: el brazo sigue perfecto y no hay contactos. Sirve para ver antes de grabar si una
herramienta nueva (alta, lejana) hace saltar los límites: C23 (tope articular), C24 (velocidad articular) o tiempo agotado.
"""
import argparse
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "visuomotor_bringup/visuomotor_bringup")]
import experts as E  # noqa: E402
import virtual_control_box as B  # noqa: E402
import xarm5_interface as I  # noqa: E402
from simulated_bridge import Bridge, flange, quat_of  # noqa: E402

P = yaml.safe_load((HERE / "grabacion_params.yaml").read_text())
PUENTE = [HERE.parents[2] / f"visuomotor_bringup/config/xarm5/{f}.yaml" for f in ("xarm5_real_params", "xarm5_wrist_v2_params")]
FPS, FISICA = int(P["imagenes_hz"]), 120


class Caja(B.VirtualControlBox):
    """La caja de control virtual sin abrir puertos: el brazo sigue la referencia sin error."""

    def _listen(self, *_):
        pass


def prueba(arg):
    """Una aproximación. Devuelve el resultado, el tiempo, la velocidad articular más alta, la fracción del tiempo con la herramienta a la vista y el estado
    en que falló (t, x, y, z, inclinación, giro, distancia hombro-muñeca)."""
    experto, p, cierre, semilla = arg
    caja, n = Caja(), P["inicio"]
    puente = Bridge(PUENTE, P["limites"], caja)
    s = flange(puente.home) + np.random.default_rng(semilla).normal(0, [n["ruido_m"]] * 3 + [n["ruido_rad"]] * 2)
    caja.reset(list(B.inverse((*s[:3], *I.quat_to_rpy(quat_of(s))), puente.home) or puente.home), 0.0)
    puente.arm()
    cmd, ex, vmax, vista, k = flange(caja.meas_q), E.EXPERTS[experto](), 0.0, [], 0
    estado = lambda t: (t, *np.round(flange(caja.meas_q), 3).tolist(), round(puente.reach.reach(flange(caja.meas_q)[:3], -flange(caja.meas_q)[3]), 3))
    for paso in range(int(P["aproximacion_max_s"] * FPS)):
        cmd, listo = ex.step(cmd, E.make_goal(p, cierre, cmd[4]), p)
        if listo:
            return "llegó", paso / FPS, vmax, float(np.mean(vista)), None
        puente.target = (cmd[:3].copy(), quat_of(cmd))
        for _ in range(FISICA // FPS):
            if k % round(FISICA / puente.hz) == 0:
                puente.tick()
            caja.step(1 / FISICA)
            k += 1
            vmax = max(vmax, *map(abs, caja.meas_dq))
            if caja.err:
                return f"C{caja.err}", paso / FPS, vmax, float(np.mean(vista)), estado(paso / FPS)
        vista.append(bool(E.visible(flange(caja.meas_q), p)[0]))
    return "no llegó", P["aproximacion_max_s"], vmax, float(np.mean(vista)), estado(P["aproximacion_max_s"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--alto", type=float, nargs="+", default=[0.029, 0.133, 0.282, 0.386])
    ap.add_argument("--experto", default="campo", choices=list(E.EXPERTS))
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--procesos", type=int, default=8)
    ap.add_argument("--fallas", type=int, default=0, help="cuántas fallas mostrar por altura")
    a = ap.parse_args()
    z, puente = P["zona"], Bridge(PUENTE, P["limites"], None)
    for alto in a.alto:
        rng, args = np.random.default_rng(0), []
        while len(args) < a.n:
            p = np.array([rng.uniform(z["x_m"][0] - 0.05, z["x_m"][1] + 0.05), rng.uniform(z["y_m"][0], z["y_m"][1]), alto])
            c = rng.uniform(-math.pi / 2, math.pi / 2)
            if puente.reachable(E.make_goal(p, c)):                                  # el mismo filtro del grabador
                args.append((a.experto, p, c, len(args)))
        with ProcessPoolExecutor(a.procesos) as ex:
            r = list(ex.map(prueba, args, chunksize=4))
        ok = [x for x in r if x[0] == "llegó"]
        q = lambda i: np.percentile([x[i] for x in ok], [50, 90, 100]).round(2).tolist() if ok else None
        print(f"alto {alto:.3f} m: {dict(Counter(x[0] for x in r))} | de las que llegan, mediana/p90/máx: {q(1)} s, {q(2)} rad/s (límite 3,14) | a la vista {np.mean([x[3] for x in r]):.2f}", flush=True)
        for (_, p, c, _), x in [y for y in zip(args, r) if y[1][0] != "llegó"][:a.fallas]:
            print("   ", x[0], "punto", p.round(3).tolist(), f"cierre {math.degrees(c):.0f}°, en t, x, y, z, incl, giro, alcance:", x[4])


if __name__ == "__main__":
    main()
