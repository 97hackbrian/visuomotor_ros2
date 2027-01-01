"""Configuración común de pytest para la suite.

Aislamiento de la base de experimentos: ``visuomotor_core/utils/tracker.py`` escribe en ``experiments/experiments.db``
(versionada en git) salvo que ``VISUOMOTOR_DB_PATH`` apunte a otra base. Sin este aislamiento, cada corrida de pytest
reescribía en la base real filas de prueba con rutas ``/tmp/test_zarr_merge_*`` (tabla ``datasets``, desde el
2026-11-02; limpiadas el 2026-11-22). Los subprocesos que lanzan las pruebas heredan la variable.
"""

import os
import sys
from pathlib import Path

import pytest


@pytest.fixture(autouse=True, scope="session")
def _isolated_experiments_db(tmp_path_factory):
    previous = os.environ.get("VISUOMOTOR_DB_PATH")
    os.environ["VISUOMOTOR_DB_PATH"] = str(tmp_path_factory.mktemp("experiments_db") / "experiments_test.db")
    yield
    if previous is None:
        os.environ.pop("VISUOMOTOR_DB_PATH", None)
    else:
        os.environ["VISUOMOTOR_DB_PATH"] = previous


@pytest.fixture(autouse=True, scope="session")
def _expert_without_the_private_shapes():
    """The shapes of the user's wrist are not in git (build_collision_model.sh makes them). Without them the expert refuses to work, which is right when recording; the tests that only look at its motion go on without
    that part, and tests/test_self_collision.py has a robot of its own."""
    root = Path(__file__).resolve().parents[1]
    if (root / "visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.npz").exists():
        yield
        return
    sys.path.insert(0, str(root / "tools/sim/celda_xarm5"))
    try:
        import experts
    except ImportError:                                                    # somewhere without its libraries: nobody is going to use it
        yield
        return
    keep, experts.planner = experts.planner, lambda: None
    yield
    experts.planner = keep
