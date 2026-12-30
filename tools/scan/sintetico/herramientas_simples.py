"""Rociador y recolector hechos con formas simples (cilindros, conos y cajas) para ensayar el escaneo: geometría, poses de cada
cara y la malla exacta SIN caras internas (las tapas que quedan dentro de otra pieza no se ven nunca y no deben contar como
superficie que falta). Solo NumPy: lo usan ``ensayo_herramientas.py`` (Isaac Sim) y ``malla_exacta.py`` (sin Isaac).

Marco de la herramienta: z hacia arriba de la primera cara, base en z = 0. Mundo de la escena: x = X del tablero, y = -Y, z = -Z.
"""
import math

import numpy as np

CX, CY, TACO = 0.162, -0.126, 0.04                       # centro del patrón del tablero y alto del taco (como video_escaneo.py)
L_PIEZA, G3 = 0.040, 0.003                               # placa de 40 mm y 3 mm


def T_of(R3, p):
    T = np.eye(4); T[:3, :3] = R3; T[:3, 3] = p; return T


def rotx(a): return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def rotz(a): return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


ROT_X = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)      # z del cilindro -> x


class Parte:
    """Una pieza cerrada: malla (V, F) y su prueba de "adentro" analítica. R, p: pose en el marco de la herramienta."""

    def __init__(self, nombre, tipo, dims, color, R=np.eye(3), p=(0, 0, 0)):
        self.nombre, self.tipo, self.dims, self.color, self.R, self.p = nombre, tipo, dims, color, np.asarray(R, float), np.asarray(p, float)
        if tipo == "tronco":                                    # r0, r1, z0, z1
            r0, r1, z0, z1 = dims; n = 64
            a = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = lambda r, z: np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]
            V = np.vstack([ring(r0, z0), ring(r1, z1), [[0, 0, z0], [0, 0, z1]]]); F = []
            for i in range(n):
                j = (i + 1) % n; F += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
            V, F = V, np.array(F)
        else:                                                   # caja: lo, hi
            lo, hi = np.asarray(dims[0], float), np.asarray(dims[1], float)
            V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        self.V, self.F = V @ self.R.T + self.p, F

    def adentro(self, P, tol=0.0):
        q = (np.asarray(P) - self.p) @ self.R                  # al marco propio
        if self.tipo == "tronco":
            r0, r1, z0, z1 = self.dims; u = np.clip((q[:, 2] - z0) / (z1 - z0), 0, 1)
            return (q[:, 2] >= z0 - tol) & (q[:, 2] <= z1 + tol) & (np.hypot(q[:, 0], q[:, 1]) <= r0 + u * (r1 - r0) + tol)
        lo, hi = np.asarray(self.dims[0]), np.asarray(self.dims[1])
        return np.all((q >= lo - tol) & (q <= hi + tol), 1)


def herramienta(nombre):
    """Partes, pieza de unión (T_conjunto_A), poses de cada cara en el mundo, punto de mira, distancia y si va el taco."""
    if nombre == "rociador":
        P = [Parte("botella", "tronco", (0.065, 0.065, 0.0, 0.19), "verde"), Parte("hombro", "tronco", (0.065, 0.030, 0.19, 0.21), "verde"),
             Parte("cuello", "tronco", (0.030, 0.030, 0.21, 0.245), "negro"), Parte("bomba", "caja", ((-0.035, -0.0225, 0.245), (0.035, 0.0225, 0.275)), "negro"),
             Parte("pico", "tronco", (0.009, 0.007, 0.0, 0.075), "negro", ROT_X.T, (-0.035, 0, 0.26)),
             Parte("brazo", "caja", ((0.035, -0.015, 0.25), (0.105, 0.015, 0.272)), "negro"), Parte("mango", "caja", ((0.085, -0.015, 0.165), (0.105, 0.015, 0.25)), "gris")]
        PC = np.array([-0.065 - 0.0005 - L_PIEZA / 2, 0.0, 0.14]); R_A = np.c_[[-1, 0, 0], [0, 0, 1], [0, 1, 0]]     # aleta bajo el pico; A mira a +y
        R_LIE = np.c_[[0, 1, 0], [0, 0, 1], [1, 0, 0]].astype(float)                                                   # acostado: el pico mira a -y
        poses = {1: T_of(rotz(math.radians(12)), (CX, CY, 0.0)), 2: T_of(rotz(math.radians(-8)) @ R_LIE, (CX - 0.137, CY + 0.01, 0.065))}
        return dict(partes=P, T_CJ_A=T_of(np.asarray(R_A, float), PC), poses=poses, mira={1: 0.13, 2: 0.07}, dist=0.52, taco={1: False, 2: False})
    P, bar, gap = [], 0.006, 0.020                       # canasta calada: barras de 6 mm cada 2 cm; boca abierta hacia -x
    X0, X1, Y, Z = -0.13, 0.05, 0.06, 0.12
    for k, x in enumerate(np.arange(X0, X1 + 1e-6, gap)):
        P += [Parte(f"aro{k}_a", "caja", ((x - bar / 2, -Y, 0), (x + bar / 2, -Y + 0.004, Z)), "naranja"), Parte(f"aro{k}_b", "caja", ((x - bar / 2, Y - 0.004, 0), (x + bar / 2, Y, Z)), "naranja"),
              Parte(f"aro{k}_c", "caja", ((x - bar / 2, -Y, 0), (x + bar / 2, Y, 0.004)), "naranja"), Parte(f"aro{k}_d", "caja", ((x - bar / 2, -Y, Z - 0.004), (x + bar / 2, Y, Z)), "naranja")]
    for k, z in enumerate(np.arange(0.01, Z - 0.005, gap)):
        P += [Parte(f"larg{k}_a", "caja", ((X0, -Y, z - bar / 2), (X1, -Y + 0.004, z + bar / 2)), "naranja"), Parte(f"larg{k}_b", "caja", ((X0, Y - 0.004, z - bar / 2), (X1, Y, z + bar / 2)), "naranja")]
    for k, y in enumerate(np.arange(-Y + 0.01, Y - 0.005, gap)):
        P += [Parte(f"pis{k}", "caja", ((X0, y - bar / 2, 0), (X1, y + bar / 2, 0.004)), "naranja"), Parte(f"tec{k}", "caja", ((X0, y - bar / 2, Z - 0.004), (X1, y + bar / 2, Z)), "naranja")]
    P += [Parte("fondo", "caja", ((X1, -Y, 0), (X1 + 0.004, Y, Z)), "naranja"), Parte("tubo", "tronco", (0.0125, 0.0125, 0.0, 0.08), "gris", ROT_X, (X1 + 0.004, 0, Z / 2))]
    PC = np.array([-0.04, -Y - 0.0005 - L_PIEZA / 2, 0.06]); R_A = np.c_[[0, -1, 0], [1, 0, 0], [0, 0, 1]]           # aleta horizontal en el costado; A arriba
    poses = {1: T_of(rotz(math.radians(10)), (CX, CY, TACO)), 2: T_of(rotz(math.radians(-12)) @ rotx(math.pi), (CX + 0.006, CY + 0.004, TACO + Z))}
    return dict(partes=P, T_CJ_A=T_of(np.asarray(R_A, float), PC), poses=poses, mira={1: 0.10, 2: 0.10}, dist=0.44, taco={1: True, 2: True})


def malla_exacta(partes, lado_max=0.003, eps=1e-4):
    """La superficie que se puede ver: triángulos partidos hasta ``lado_max`` y sin los que quedan dentro de otra pieza (se mira un
    punto a ``eps`` del centro, hacia afuera, para que las tapas que se tocan cara a cara también se descarten)."""
    Vs, Fs, off = [], [], 0
    for i, pa in enumerate(partes):
        V, F = pa.V, pa.F
        for _ in range(12):                                     # partir los triángulos largos en 4 (las grietas no importan para medir)
            T = V[F]; lado = np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1); big = lado > lado_max
            if not big.any():
                break
            Fb = F[big]; m01, m12, m20 = (V[Fb[:, 0]] + V[Fb[:, 1]]) / 2, (V[Fb[:, 1]] + V[Fb[:, 2]]) / 2, (V[Fb[:, 2]] + V[Fb[:, 0]]) / 2
            n = len(V); k = len(Fb); V = np.vstack([V, m01, m12, m20]); a, b, c = n + np.arange(k), n + k + np.arange(k), n + 2 * k + np.arange(k)
            F = np.vstack([F[~big], np.c_[Fb[:, 0], a, c], np.c_[a, Fb[:, 1], b], np.c_[c, b, Fb[:, 2]], np.c_[a, b, c]])
        T = V[F]; c = T.mean(1); nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-15)
        nrm[pa.adentro(c + eps * nrm)] *= -1                    # normal hacia afuera de la propia pieza
        p = c + eps * nrm; oculto = np.zeros(len(F), bool)
        for j, pb in enumerate(partes):
            if j != i:
                oculto |= pb.adentro(p)
        Vs.append(V); Fs.append(F[~oculto] + off); off += len(V)
    return np.vstack(Vs), np.vstack(Fs)


def escribir_ply(path, P, F):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
        f.writelines(f"{a:.7f} {b:.7f} {c:.7f}\n" for a, b, c in P); f.writelines(f"3 {a} {b} {c}\n" for a, b, c in F)
