"""Limpieza de nodos de run_headless_system.sh (tools/sim/sim_cleanup_lib.sh) con procesos falsos, sin simulación.

Usa nombres ficticios (zzfake_*): no toca ningún proceso real de la simulación.
"""
import subprocess
import time
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "tools/sim/sim_cleanup_lib.sh"
NAMES = ["zzfake_ctrl", "zzfake_smoother", "zzfake_rsp", "zzfake_republish"]


def sh(cmd, **kw):
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, **kw)


def alive(name):
    return sh(f"pgrep -f '[{name[0]}]{name[1:]}'").returncode == 0


def test_bracket_pattern_and_defaults():
    out = sh(f"source {LIB}; sim_bracket_pattern ros2_control_node; echo; sim_pkill_script lite6_cartesian republish").stdout
    assert "[r]os2_control_node" in out
    assert "pkill -9 -f '[l]ite6_cartesian'" in out and "pkill -9 -f '[r]epublish'" in out
    d = sh(f"source {LIB}; sim_pkill_script \"${{SIM_ROS_KILL_PATTERNS[@]}}\"").stdout
    assert d.count("pkill") == 9 and "[r]obot_state_publisher" in d


def test_cleanup_kills_all_fakes_and_survives():
    procs = [subprocess.Popen(["bash", "-c", f"exec -a {n} sleep 600"]) for n in NAMES]
    try:
        time.sleep(0.5)
        assert all(alive(n) for n in NAMES)
        # como en run_headless_system.sh: el script va dentro de un bash -c cuyo argv contiene los patrones
        script = sh(f"source {LIB}; sim_pkill_script {' '.join(NAMES)}").stdout
        r = sh(f"{script}\necho LLEGO_AL_FINAL")
        assert "LLEGO_AL_FINAL" in r.stdout            # el shell de limpieza no se mata a sí mismo
        time.sleep(0.5)
        assert not any(alive(n) for n in NAMES)
        assert all(p.wait(timeout=5) is not None for p in procs)
    finally:
        for p in procs:
            p.kill()


def test_naive_pkill_kills_its_own_shell():
    """Documenta el defecto original: sin el corchete, el pkill -f mata al bash -c que lo contiene."""
    p = subprocess.Popen(["bash", "-c", "exec -a zzfake_victim sleep 600"])
    try:
        time.sleep(0.3)
        r = sh("pkill -9 -f 'zzfake_victim' 2>/dev/null || true\necho LLEGO_AL_FINAL")
        assert "LLEGO_AL_FINAL" not in r.stdout and r.returncode != 0
        p.kill()
    finally:
        p.kill()
        sh("pkill -9 -f '[z]zfake_victim'")
