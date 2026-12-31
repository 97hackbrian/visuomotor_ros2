"""Qué le toca a cada demostración: herramienta, lugar en la mesa, giro, altura de la mesa, cómo está rodada y semilla del ambiente. Sin Isaac ni ROS.

Antes la pose salía de Halton con el número de demostración (bases 2, 3, 5, 7), y las herramientas se turnan de a cinco: cada una quedaba en un quinto de los giros.
Además el ambiente (``environment_node._sorteo``) usa las mismas bases: el escenario iba atado a la mitad de la mesa en x. Ahora cada herramienta tiene sus propios
bloques de ``TAM`` demostraciones: en cada bloque, cada factor recorre todo su rango por partes iguales y en un orden al azar (hipercubo latino), que no puede coincidir
con el turno de las herramientas ni con el ambiente. Lo comprueba ``tests/test_sorteo_demostraciones.py``.
"""
from functools import lru_cache

import numpy as np

TAM = 50                                               # 250 demostraciones por equipo = un bloque de cada una de las 5 herramientas
SEMILLAS = 1000                                        # de ambiente, por herramienta
SAL = 17                                                # de 40 probadas, la que menos ata la pose y el ambiente en las 500 demostraciones con la semilla 10000


@lru_cache(maxsize=None)
def _bloque(semilla, tool, b):
    """Cinco números en [0, 1) por demostración. De 200 órdenes al azar, el que menos ata los factores entre sí y mejor reparte los lugares de la mesa."""
    best = None
    for k in range(200):
        rng = np.random.default_rng([semilla, tool, b, k, SAL])
        U = (np.stack([rng.permutation(TAM) for _ in range(5)], 1) + rng.random((TAM, 5))) / TAM
        tied = np.abs(np.corrcoef(U.T) - np.eye(5)).max()
        empty = np.ptp(np.histogram2d(U[:, 0], U[:, 1], bins=4, range=[[0, 1], [0, 1]])[0]) / TAM
        if best is None or tied + 2 * empty < best[0]:
            best = (tied + 2 * empty, U)
    return best[1]


def demostracion(i, n, semilla):
    """Demostración ``i`` con ``n`` herramientas: (índice de la herramienta, [x, y, giro, altura, rodado] en [0, 1), semilla del ambiente)."""
    tool, j = i % n, i // n
    assert j < SEMILLAS, f"más de {SEMILLAS} demostraciones por herramienta: las semillas de ambiente se repetirían"
    return tool, _bloque(semilla, tool, j // TAM)[j % TAM], semilla + SEMILLAS * tool + j
