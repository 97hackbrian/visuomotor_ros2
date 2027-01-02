#!/usr/bin/env python3
"""Sirve una política a evaluar_politica.py por un socket local: el simulador no carga PyTorch y la política no carga Isaac.

    python3 tools/sim/celda_xarm5/politica_servidor.py --checkpoint visuomotor_core/outputs/<run>/checkpoints/epoch_N [--puerto 5791]
    python3 tools/sim/celda_xarm5/politica_servidor.py --quieta          # comprobación: no se mueve ni cierra (debe dar 0 %)
La carga y la inferencia son las de la Jetson (``tools/xarm5/replay_policy_offline.py``: pasos DDIM, ``n_action_steps``, ensemble y recomposición
``relative_ee`` de ``deploy/jetson/config/jetson_policy_params.yaml``). El ejecutor (binarizador del gripper, auto-stop, HOME3) está del lado del simulador.
A model with a tool selector is asked for the tool of each trial (``tool`` of ``reinicio``); ``--selector empty`` asks for nothing, and ``--selector sickle`` always for that one.
Protocolo: una línea JSON por pedido; ``paso`` lleva detrás los bytes de la imagen (uint8, RGB, ``forma``). Contesta una línea JSON.
"""
import argparse
import json
import socket
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--checkpoint")
g.add_argument("--quieta", action="store_true")
ap.add_argument("--params", default=str(REPO / "deploy/jetson/config/jetson_policy_params.yaml"))
ap.add_argument("--puerto", type=int, default=5791)
ap.add_argument("--selector", default="asked", help="asked: the tool of each trial; empty: none; or the name of a tool, always that one")
ap.add_argument("--una-conexion", action="store_true", help="termina cuando se cierra la primera conexión")
a = ap.parse_args()


class Quieta:
    info = {"politica": "quieta"}

    def reiniciar(self, _semilla, _tool):
        pass

    def paso(self, _img, estado):
        return np.r_[estado[:7], 0.0, 0.0]


class Difusion:
    def __init__(self, ckpt, params_file):
        import torch
        import yaml
        sys.path[:0] = [str(REPO / "tools/xarm5"), str(REPO / "visuomotor_core")]
        from replay_policy_offline import load_policy
        self.torch = torch
        self.params = yaml.safe_load(open(params_file))["policy_node"]["ros__parameters"]
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = load_policy(Path(ckpt), self.params, self.dev)
        assert not self.policy.config.point_cloud_input, "la nube de puntos de entrada no está implementada en el evaluador"
        self.info = {"politica": "difusion", "checkpoint": str(ckpt), "num_inference_steps": self.params["num_inference_steps"], "n_action_steps": self.params["n_action_steps"],
                     "use_temporal_ensemble": self.params["use_temporal_ensemble"], "dispositivo": str(self.dev)}
        self.tools, self.asks = self.policy.config.selector_tools, {}
        if self.tools:
            assert a.selector in ("asked", "empty", *self.tools), f"--selector {a.selector}: the model knows {self.tools}"
            self.info.update(selector=a.selector, selector_tools=self.tools, selector_in_vision=self.policy.config.selector_in_vision)

    def reiniciar(self, semilla, tool):
        if self.tools:
            self.asks = {"observation.selector": self.policy.selector_for({"asked": tool, "empty": None}.get(a.selector, a.selector), device=self.dev)}
        self.torch.manual_seed(semilla)
        self.policy.reset()
        if hasattr(self.policy, "active_chunks"):
            self.policy.active_chunks = []

    def paso(self, img, estado):
        t = self.torch
        with t.no_grad():
            obs = {"observation.image": (t.from_numpy(img).to(t.float32).permute(2, 0, 1)[None] / 255.0).to(self.dev),
                   "observation.state": t.from_numpy(estado.astype(np.float32))[None].to(self.dev), **self.asks}
            return self.policy.select_action(obs).squeeze(0).float().cpu().numpy()


pol = Quieta() if a.quieta else Difusion(a.checkpoint, a.params)
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", a.puerto))
srv.listen(1)
print(f"LISTA {json.dumps(pol.info)} en 127.0.0.1:{a.puerto}", flush=True)
while True:
    con, _ = srv.accept()
    f = con.makefile("rb")
    try:
        for line in f:
            m = json.loads(line)
            try:
                if m["tipo"] == "info":
                    r = pol.info
                elif m["tipo"] == "reinicio":
                    pol.reiniciar(int(m["semilla"]), m.get("tool"))
                    r = {"ok": True}
                elif m["tipo"] == "paso":
                    forma = tuple(m["forma"])
                    img = np.frombuffer(f.read(int(np.prod(forma))), np.uint8).reshape(forma)
                    r = {"accion": [float(v) for v in pol.paso(img, np.asarray(m["estado"], np.float32))]}
                else:
                    r = {"error": f"tipo desconocido {m['tipo']}"}
            except Exception as x:  # noqa: BLE001 - el simulador tiene que enterarse
                r = {"error": repr(x)}
            con.sendall((json.dumps(r) + "\n").encode())
    finally:
        con.close()
    if a.una_conexion:
        break
