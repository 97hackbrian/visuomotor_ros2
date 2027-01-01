"""Where the tool of each demonstration with a single one goes: three numbers in [0, 1) for its place on the table (x, y) and its yaw. No Isaac and no ROS.

What it gets from each group of the recipe (scene, table height, rest pose, lighting…) is decided by demo_recipe.py; this only draws the pose (plan_catalogs.py turns it into metres). Each tool has its
own blocks of ``BLOCK`` demonstrations: in each block every factor goes over its whole range in equal parts and in a random order (Latin hypercube), which cannot fall in step with the environment. Halton
with the number of the demonstration did: when the tools took turns in fives, each one was left in a fifth of the yaws. ``tests/test_demo_draws.py`` checks it.
"""
from functools import lru_cache

import numpy as np

BLOCK = 50                                             # 260 demonstrations with a single tool in a catalogue of 400: five blocks and a fifth of another
SALT = 12                                              # of 60 tried, the one that ties the pose and the environment the least in the five catalogues of 400 with seed 10000 (0.14)


@lru_cache(maxsize=None)
def _block(seed, tool, b):
    """Of 200 random orders, the one that ties the factors the least and spreads the places on the table the best."""
    best = None
    for k in range(200):
        rng = np.random.default_rng([seed, tool, b, k, SALT])
        U = (np.stack([rng.permutation(BLOCK) for _ in range(3)], 1) + rng.random((BLOCK, 3))) / BLOCK
        tied = np.abs(np.corrcoef(U.T) - np.eye(3)).max()
        empty = np.ptp(np.histogram2d(U[:, 0], U[:, 1], bins=4, range=[[0, 1], [0, 1]])[0]) / BLOCK
        if best is None or tied + 2 * empty < best[0]:
            best = (tied + 2 * empty, U)
    return best[1]


def pose(seed, tool, turn):
    """The three numbers of demonstration ``turn`` of the tool number ``tool`` (in alphabetical order)."""
    return _block(seed, tool, turn // BLOCK)[turn % BLOCK]
