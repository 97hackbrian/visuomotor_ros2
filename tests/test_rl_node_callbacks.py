"""Los callbacks del nodo RL deben tener la firma que llama VectorRollout (multi_domain_envs.py).

Regresión del 2026-12-17: _close_episode(ep, itr, outcome) frente a close_episode(env_id, ep, itr, outcome) tiraba
el entrenamiento al cerrar el primer episodio; las pruebas de VectorRollout usaban callbacks falsos y no lo vieron.
"""
import inspect

import pytest

rl_train_node = pytest.importorskip("visuomotor_ros2.rl_train_node")

# nombre del método del nodo -> argumentos posicionales con que lo llama VectorRollout
CONTRACT = {
    "_make_episode": ("env_id", "itr", "info"),
    "_close_episode": ("env_id", "ep", "itr", "outcome"),
    "_on_substep": ("env_id", "ep", "r", "value", "a_sub", "info"),
    "_on_macro": ("env_id", "ep", "n_substeps"),
}


@pytest.mark.parametrize("name,args", sorted(CONTRACT.items()))
def test_node_callback_signature_matches_vector_rollout(name, args):
    sig = inspect.signature(getattr(rl_train_node.RLTrainNode, name))
    params = [p for p in sig.parameters.values() if p.name != "self"]
    required = [p for p in params if p.default is inspect.Parameter.empty]
    assert len(required) == len(args), f"{name}{sig}: VectorRollout lo llama con {len(args)} argumentos {args}"
    sig.bind(None, *args)   # self + los argumentos de VectorRollout
