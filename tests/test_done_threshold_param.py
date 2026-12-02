"""Pruebas del umbral de done (action[8]) como parámetro `neural_auto_stop_threshold` en simulación."""
import ast
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
YAML_PATH = ROOT / "visuomotor_ros2" / "config" / "rl_training_params.yaml"
GYM = ROOT / "visuomotor_ros2" / "visuomotor_ros2" / "gym_ros2_env.py"
RL_NODE = ROOT / "visuomotor_ros2" / "visuomotor_ros2" / "rl_train_node.py"
COMPARE = ROOT / "tools" / "compare_models.py"
EVAL = ROOT / "tools" / "evaluate_convergence_checkpoints.py"


def _params():
    return yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))["rl_train_node"]["ros__parameters"]


def _literal_done_comparisons(path):
    """Comparaciones donde `done_flag` se contrasta con un literal numérico."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(isinstance(o, ast.Name) and o.id == "done_flag" for o in operands) and any(
                isinstance(o, ast.Constant) and isinstance(o.value, (int, float)) for o in operands
            ):
                bad.append(node.lineno)
    return bad


def test_yaml_tiene_umbral():
    assert _params()["neural_auto_stop_threshold"] == 0.5


def test_sin_literales_en_comparaciones_de_done():
    for path in (GYM, COMPARE, EVAL):
        assert _literal_done_comparisons(path) == [], path.name


def test_rl_train_node_declara_y_pasa_al_entorno():
    src = RL_NODE.read_text(encoding="utf-8")
    tree = ast.parse(src)
    declarado = False
    en_lista = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "declare_parameter"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "neural_auto_stop_threshold"
        ):
            declarado = True
        if isinstance(node, ast.List):
            vals = [e.value for e in node.elts if isinstance(e, ast.Constant)]
            if "reward_false_done_penalty" in vals and "neural_auto_stop_threshold" in vals:
                en_lista = True
    assert declarado and en_lista


def test_load_rl_params_devuelve_umbral():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import evaluate_convergence_checkpoints as ev
    finally:
        sys.path.pop(0)
    assert ev.load_rl_params(YAML_PATH)["neural_auto_stop_threshold"] == 0.5
