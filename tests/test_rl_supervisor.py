"""Pruebas del supervisor de relanzamiento (rl_supervisor.sh, rl_supervisor_logic.py, host_power_caps.sh).

Sin Docker, tmux, systemd, simulación ni root: el bash corre con ``--dry-run`` y dobles (stubs) de docker, tmux y
systemctl en un PATH temporal; los topes de potencia, con un sysfs falso.
"""
import csv
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SIM = REPO / "tools" / "sim"
sys.path.insert(0, str(SIM))
import rl_supervisor_logic as lg  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("flock") is None, reason="sin bash/flock")


# --------------------------------------------------------------------------- datos sintéticos
def make_train_run(run: Path, last_iter=2, phase="rollout", live_age=0.0, with_last=False, with_stop=False):
    run.mkdir(parents=True, exist_ok=True)
    with open(run / "rl_iterations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["schema_version", "iteration"])
        for i in range(1, last_iter + 1):
            w.writerow([1, i])
    live = run / "live_status.json"
    live.write_text(json.dumps({"iteration": last_iter + 1, "phase": phase}))
    t = time.time() - live_age
    os.utime(live, (t, t))
    if with_last:
        (run / "last").mkdir()
        (run / "last" / "rl_state.pt").write_bytes(b"x")
    if with_stop:
        (run / "STOP").write_text("")


EVAL_COLS = ["model_id", "pose_set", "pose_id", "seed", "outcome"]


def make_poses(path: Path, n=4):
    doc = {"pose_set": "ps", "poses": [{"pose_id": f"p{i}", "split": "test", "tier": "in", "x_w": 0} for i in range(n)]
           + [{"pose_id": "v0", "split": "val", "tier": "in"}]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def write_eval_csv(path: Path, models, pose_ids, age=0.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(EVAL_COLS)
        for m in models:
            for p in pose_ids:
                w.writerow([m, "ps", p, 0, "success"])
    t = time.time() - age
    os.utime(path, (t, t))


# --------------------------------------------------------------------------- lógica en Python
def test_train_state_finished_by_csv(tmp_path):
    make_train_run(tmp_path / "r", last_iter=3)
    st = lg.train_state(tmp_path / "r", iterations=3, stale_s=100)
    assert st["finished"] == 1 and st["last_iteration"] == 3


def test_train_state_finished_by_phase_only_if_iteration_reached(tmp_path):
    run = tmp_path / "r"
    make_train_run(run, last_iter=1, phase="finished")      # live iteration = 2
    assert lg.train_state(run, iterations=2, stale_s=100)["finished"] == 1
    assert lg.train_state(run, iterations=5, stale_s=100)["finished"] == 0   # se amplió el objetivo


def test_train_state_alive_stale_and_resume(tmp_path):
    run = tmp_path / "r"
    make_train_run(run, last_iter=1, live_age=5)
    st = lg.train_state(run, 10, 60)
    assert st["finished"] == 0 and st["stale"] == 0 and st["has_state"] == 0
    make_train_run(run, last_iter=1, live_age=500, with_last=True)
    st = lg.train_state(run, 10, 60)
    assert st["stale"] == 1 and st["has_state"] == 1


def test_train_state_checkpoint_counts_as_state_and_stop(tmp_path):
    run = tmp_path / "r"
    make_train_run(run, with_stop=True)
    (run / "checkpoints" / "iter_10").mkdir(parents=True)
    assert lg.train_state(run, 10, 60)["has_state"] == 0
    (run / "checkpoints" / "iter_10" / "rl_state.pt").write_bytes(b"x")
    st = lg.train_state(run, 10, 60)
    assert st["has_state"] == 1 and st["stop_requested"] == 1


def test_train_state_missing_run(tmp_path):
    st = lg.train_state(tmp_path / "nada", 5, 60)
    assert st["run_exists"] == 0 and st["finished"] == 0 and st["stale"] == 1


def test_eval_state_finished_partial_and_merge(tmp_path):
    poses = tmp_path / "poses.json"
    make_poses(poses, n=4)
    args = f"--models a=/x,b=/y --poses {poses} --split test --seed 0 --n-action-steps 3"
    out = tmp_path / "ev"
    write_eval_csv(out / "eval_d42.csv", ["a", "b"], ["p0", "p2"])
    write_eval_csv(out / "eval_d43.csv", ["a"], ["p1", "p3"])
    st = lg.eval_state(out, 600, args)
    assert st["finished"] == 0 and st["expected_rows"] == 8 and st["done_rows"] == 6
    write_eval_csv(out / "eval_d43.csv", ["a", "b"], ["p1", "p3"])
    st = lg.eval_state(out, 600, args)
    assert st["finished"] == 1 and st["needs_merge"] == 1          # falta eval_episodes.csv
    write_eval_csv(out / "eval_episodes.csv", ["a", "b"], ["p0", "p1", "p2", "p3"])
    assert lg.eval_state(out, 600, args)["needs_merge"] == 0


def test_eval_state_stale_uses_newest_file(tmp_path):
    poses = tmp_path / "poses.json"
    make_poses(poses)
    args = f"--models a=/x --poses {poses}"
    out = tmp_path / "ev"
    write_eval_csv(out / "eval_d42.csv", ["a"], ["p0"], age=5000)
    assert lg.eval_state(out, 600, args)["stale"] == 1
    (out / "eval_d42.log").write_text("x")
    assert lg.eval_state(out, 600, args)["stale"] == 0
    assert lg.eval_state(tmp_path / "vacio", 600, args)["stale"] == 1


# --------------------------------------------------------------------------- bash con dobles
DOCKER_STUB = r'''#!/usr/bin/env bash
echo "docker $*" >> "$STUB_LOG"
case "$1" in
  info) if [[ "$*" == *SecurityOptions* ]]; then echo "[name=seccomp name=rootless]"; fi; exit 0 ;;
  ps) for n in $STUB_RUNNING; do echo "$n"; done; exit 0 ;;
  start|stop) exit 0 ;;
  exec)
    shift
    while [[ "$1" == -* ]]; do case "$1" in -u|-w) shift 2 ;; *) shift ;; esac; done
    shift                                   # contenedor
    case "$1" in
      pgrep) echo "${STUB_PROC_COUNT:-0}"; [[ "${STUB_PROC_COUNT:-0}" -gt 0 ]]; exit $? ;;
      pkill) exit 0 ;;
      bash)
        script="$3"
        if [[ "$script" == *"ros2 topic echo"* ]]; then exit "${STUB_JOINT_RC:-0}"; fi
        if [[ "$script" == *"rl_supervisor_logic.py"* ]]; then
          cmd="${script##*cd /ros; }"; cmd="${cmd//\/ros\//$STUB_ROOT/}"
          cd "$STUB_ROOT" && PYTHONPATH="$STUB_ROOT/visuomotor_ros2:${PYTHONPATH:-}" exec bash -c "$cmd"
        fi
        echo "(stub) bash -c ${script:0:80}" >> "$STUB_LOG"; exit 0 ;;
      *) exit 0 ;;
    esac ;;
esac
exit 0
'''
TMUX_STUB = '#!/usr/bin/env bash\necho "tmux $*" >> "$STUB_LOG"\n[[ "$1" == has-session ]] && exit 1\nexit 0\n'
SYSTEMCTL_STUB = '#!/usr/bin/env bash\necho "systemctl $*" >> "$STUB_LOG"\nexit 0\n'


@pytest.fixture
def box(tmp_path):
    """Un "repo" temporal con los scripts reales (copiados) y stubs en el PATH."""
    root = tmp_path / "ros"
    (root / "tools" / "sim").mkdir(parents=True)
    for f in list(SIM.glob("*.py")) + list(SIM.glob("*.sh")):
        shutil.copy(f, root / "tools" / "sim" / f.name)
    os.symlink(REPO / "visuomotor_ros2", root / "visuomotor_ros2")
    (root / "visuomotor_core" / "outputs").mkdir(parents=True)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, text in (("docker", DOCKER_STUB), ("tmux", TMUX_STUB), ("systemctl", SYSTEMCTL_STUB)):
        p = bindir / name
        p.write_text(text)
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "stub.log"
    log.write_text("")
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", STUB_LOG=str(log), STUB_ROOT=str(root),
               STUB_RUNNING="visuomotor_ros2 isaac-sim-6.0-x11", STUB_PROC_COUNT="1", STUB_JOINT_RC="0",
               HOME=str(tmp_path / "home"), XDG_RUNTIME_DIR=str(tmp_path / "xdg"))
    (tmp_path / "home").mkdir()
    (tmp_path / "xdg").mkdir()
    return type("Box", (), {"root": root, "env": env, "log": log, "tmp": tmp_path})


def write_job(box, kind="train", **extra):
    common = {"INSTANCES": "2", "ISAAC_CONTAINER": "isaac-sim-6.0-x11", "RENDER_PROFILE": "gui",
              "CAMERA_RESOLUTION": "native", "BOOT_GRACE_S": "900", "STALE_S": "1200"}
    if kind == "train":
        common.update(JOB_KIND="train", RUN="runx", ITERATIONS="3", REGIONS="experiments/r.yaml", SEED="7")
    else:
        common.update(JOB_KIND="eval", EVAL_OUT_DIR="experiments/evx",
                      EVAL_ARGS=f"--models a=/x,b=/y --poses poses.json --split test --seed 0")
    common.update(extra)
    p = box.tmp / f"{kind}.env"
    p.write_text("".join(f'{k}="{v}"\n' for k, v in common.items()))
    return p


def sup(box, *args, env_extra=None):
    env = dict(box.env, **(env_extra or {}))
    return subprocess.run(["bash", str(box.root / "tools/sim/rl_supervisor.sh"), *args], env=env,
                          capture_output=True, text=True, timeout=60)


def test_scripts_syntax():
    for f in ("rl_supervisor.sh", "rl_sim_session.sh", "host_power_caps.sh"):
        assert subprocess.run(["bash", "-n", str(SIM / f)]).returncode == 0


def test_train_finished(box):
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=3)
    r = sup(box, "run", "--job", str(write_job(box)), "--dry-run")
    assert r.returncode == 0 and "TERMINADO" in r.stdout and "rl_sim_session" not in r.stdout


def test_train_alive(box):
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=1, live_age=5, with_last=True)
    r = sup(box, "run", "--job", str(write_job(box)), "--dry-run")
    assert r.returncode == 0 and "vivo" in r.stdout and "relanzando" not in r.stdout and "+ " not in r.stdout


def test_train_dead_resumes_when_last_exists(box):
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=1, live_age=5, with_last=True)
    r = sup(box, "run", "--job", str(write_job(box)), "--dry-run", env_extra={"STUB_PROC_COUNT": "0",
                                                                           "STUB_RUNNING": "visuomotor_ros2"})
    out = r.stdout
    assert r.returncode == 0, r.stderr
    up = [l for l in out.splitlines() if "rl_sim_session.sh up" in l and l.startswith("+")]
    assert len(up) == 1
    for frag in ("--run runx", "--iterations 3", "--instances 2", "--regions experiments/r.yaml", "--seed 7", "--resume"):
        assert frag in up[0]
    assert "+ docker start isaac-sim-6.0-x11" in out          # contenedor de Isaac detenido
    assert "run_headless_system.sh stop" in out and "pkill -TERM" in out
    assert "docker start" not in box.log.read_text()          # dry-run: nada se ejecuta de verdad


def test_train_dead_without_state_no_resume(box):
    run = box.root / "visuomotor_core/outputs/runx"
    run.mkdir(parents=True)
    (run / "supervisor.log").write_text("x\n")          # el log del supervisor no cuenta como run iniciado
    (run / "supervisor_restarts.txt").write_text("1\n")
    r = sup(box, "run", "--job", str(write_job(box)), "--dry-run", env_extra={"STUB_PROC_COUNT": "0"})
    up = [l for l in r.stdout.splitlines() if "rl_sim_session.sh up" in l and l.startswith("+")]
    assert len(up) == 1 and "--resume" not in up[0]


def test_train_stale_soft_signal_relaunches_in_dry_run(box):
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=1, live_age=5000, with_last=True)
    r = sup(box, "run", "--job", str(write_job(box)), "--dry-run")
    assert "status sin actualizar" in r.stdout and "rl_sim_session.sh up" in r.stdout


def test_train_no_joint_states_is_soft_signal(box):
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=1, live_age=5, with_last=True)
    r = sup(box, "run", "--job", str(write_job(box)), "--dry-run", env_extra={"STUB_JOINT_RC": "1"})
    assert "sin /joint_states en el dominio 42" in r.stdout and "dominio 43" in r.stdout


def test_train_stop_file_blocks_relaunch(box):
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=1, with_last=True, with_stop=True)
    r = sup(box, "run", "--job", str(write_job(box)), "--dry-run", env_extra={"STUB_PROC_COUNT": "0"})
    assert "STOP presente" in r.stdout and "rl_sim_session.sh up" not in r.stdout


def test_restart_cap_exits_1(box):
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=1, with_last=True)
    job = write_job(box, MAX_RESTARTS_24H="3")
    restarts = box.root / "visuomotor_core/outputs/runx/supervisor_restarts.txt"
    now = int(time.time())
    restarts.write_text("".join(f"{now - 60 * i}\n" for i in range(3)) + f"{now - 90000}\n")   # el viejo no cuenta
    r = sup(box, "run", "--job", str(job), "--dry-run", env_extra={"STUB_PROC_COUNT": "0"})
    assert r.returncode == 1 and "reinicios en 24 h" in r.stdout and "rl_sim_session.sh up" not in r.stdout


def test_eval_finished_and_needs_merge(box):
    make_poses(box.root / "poses.json", n=2)
    out = box.root / "experiments/evx"
    write_eval_csv(out / "eval_d42.csv", ["a", "b"], ["p0"])
    write_eval_csv(out / "eval_d43.csv", ["a", "b"], ["p1"])
    r = sup(box, "run", "--job", str(write_job(box, "eval")), "--dry-run")
    assert r.returncode == 0 and "TERMINADO" in r.stdout and "merge_eval_csv.py" in r.stdout


def test_eval_dead_relaunch(box):
    make_poses(box.root / "poses.json", n=4)
    out = box.root / "experiments/evx"
    write_eval_csv(out / "eval_d42.csv", ["a", "b"], ["p0"])
    r = sup(box, "run", "--job", str(write_job(box, "eval")), "--dry-run", env_extra={"STUB_PROC_COUNT": "0"})
    o = r.stdout
    assert r.returncode == 0, r.stderr
    assert "pkill -TERM -f '[e]val_policies_sim'" in o
    assert "-n sim" in o and "run_headless_system.sh sim-only --instances 2" in o and "RENDER_PROFILE=gui" in o
    assert "eval_sharded.sh --out-dir experiments/evx --instances 2 --models a=/x,b=/y" in o
    assert o.index("-n sim") < o.index("-n eval")


def test_eval_alive(box):
    make_poses(box.root / "poses.json", n=4)
    write_eval_csv(box.root / "experiments/evx/eval_d42.csv", ["a", "b"], ["p0"])
    r = sup(box, "run", "--job", str(write_job(box, "eval")), "--dry-run")
    assert "vivo" in r.stdout and "relanzando" not in r.stdout


def test_docker_host_fallback_documented_in_code():
    text = (SIM / "rl_supervisor.sh").read_text()
    assert 'DOCKER_HOST="unix://${sock}"' in text and "docker.sock" in text


def test_install_unit(box):
    job = write_job(box)
    r = sup(box, "install-unit", "--job", str(job))
    assert r.returncode == 0, r.stderr
    unit = Path(box.env["HOME"]) / ".config/systemd/user/visuomotor-rl-supervisor.service"
    text = unit.read_text()
    for frag in ("After=docker.service", "Wants=docker.service", "Restart=on-failure", "RestartSec=60",
                 "KillMode=process", "WantedBy=default.target", "Environment=XDG_RUNTIME_DIR=%t",
                 f"ExecStart=/bin/bash {box.root}/tools/sim/rl_supervisor.sh run --job {job}"):
        assert frag in text, frag
    assert "systemctl --user daemon-reload" in box.log.read_text()
    assert "enable --now" in r.stdout and "enable --now" not in box.log.read_text()   # solo se imprime


def test_lock_prevents_second_supervisor(box):
    job = write_job(box)
    lock = box.tmp / "lock"
    env = {"SUPERVISOR_LOCKFILE": str(lock)}
    holder = subprocess.Popen(["flock", "-n", str(lock), "sleep", "5"])
    try:
        time.sleep(0.5)
        r = sup(box, "run", "--job", str(job), env_extra=env)
        assert r.returncode == 1 and "otro supervisor" in r.stderr
    finally:
        holder.kill()


# --------------------------------------------------------------------------- topes de potencia
def fake_sysfs(root: Path, ncpu=2):
    for i in range(ncpu):
        d = root / f"devices/system/cpu/cpu{i}/cpufreq"
        d.mkdir(parents=True)
        (d / "scaling_max_freq").write_text("5800000\n")
    r = root / "class/powercap/intel-rapl:0"
    r.mkdir(parents=True)
    (r / "constraint_0_power_limit_uw").write_text("253000000\n")
    (r / "constraint_1_power_limit_uw").write_text("253000000\n")
    (r / "constraint_0_name").write_text("long_term\n")
    (r / "constraint_1_name").write_text("short_term\n")


def caps(tmp_path, *args, smi=None):
    sysfs = tmp_path / "sys"
    if not sysfs.exists():
        fake_sysfs(sysfs)
    env = dict(os.environ, SYSFS_ROOT=str(sysfs), PREV_FILE=str(tmp_path / "prev"), NVIDIA_SMI=smi or "no-such-smi")
    return subprocess.run(["bash", str(SIM / "host_power_caps.sh"), *args], env=env, capture_output=True, text=True)


def test_power_caps_dry_run_does_not_write(tmp_path):
    r = caps(tmp_path, "apply", "--dry-run")
    assert r.returncode == 0, r.stderr
    assert "echo 4500000 >" in r.stdout and "echo 125000000 >" in r.stdout and "echo 180000000 >" in r.stdout
    assert (tmp_path / "sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq").read_text() == "5800000\n"
    assert not (tmp_path / "prev").exists()


def test_power_caps_apply_restore_roundtrip(tmp_path):
    smi = tmp_path / "smi"
    smi.write_text('#!/usr/bin/env bash\necho "smi $*" >> "' + str(tmp_path / "smi.log") + '"\n'
                   'if [[ "$*" == *--query-gpu=index* ]]; then echo 0; fi\n'
                   'if [[ "$*" == *power.limit* ]]; then echo 450.00; fi\nexit 0\n')
    smi.chmod(0o755)
    assert caps(tmp_path, "apply", smi=str(smi)).returncode == 0
    f = tmp_path / "sys/devices/system/cpu/cpu1/cpufreq/scaling_max_freq"
    assert f.read_text().strip() == "4500000"
    assert (tmp_path / "sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw").read_text().strip() == "125000000"
    assert "gpu:0=450" in (tmp_path / "prev").read_text()
    caps(tmp_path, "apply", smi=str(smi))                              # segunda vez: conserva los originales
    assert caps(tmp_path, "restore", smi=str(smi)).returncode == 0
    assert f.read_text().strip() == "5800000"
    assert (tmp_path / "sys/class/powercap/intel-rapl:0/constraint_1_power_limit_uw").read_text().strip() == "253000000"
    assert "-i 0 -pl 450" in (tmp_path / "smi.log").read_text()


def test_power_caps_show_and_unit(tmp_path):
    r = caps(tmp_path, "show")
    assert "cpu0 5800000" in r.stdout and "long_term" in r.stdout
    u = caps(tmp_path, "print-unit").stdout
    assert "Type=oneshot" in u and "ExecStart=" in u and "restore" in u


def test_finished_job_chains_to_next_job(box):
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=3)
    nxt = write_job(box, kind="eval")
    r = sup(box, "run", "--job", str(write_job(box, NEXT_JOB=str(nxt))), "--dry-run")
    assert r.returncode == 0 and "TERMINADO" in r.stdout and f"sigue el trabajo {nxt}" in r.stdout


def test_train_deadline_passed_and_node_gone_counts_as_finished(box):
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=1, live_age=5, with_last=True)
    r = sup(box, "run", "--job", str(write_job(box, TRAIN_DEADLINE="2000-01-01 00:00")), "--dry-run",
            env_extra={"STUB_PROC_COUNT": "0"})
    assert r.returncode == 0 and "plazo TRAIN_DEADLINE" in r.stdout and "rl_sim_session" not in r.stdout


def test_train_deadline_passed_node_alive_writes_stop(box):
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=1, live_age=5, with_last=True)
    r = sup(box, "run", "--job", str(write_job(box, TRAIN_DEADLINE="now - 60 seconds")), "--dry-run")
    assert r.returncode == 0 and "+ touch" in r.stdout and "/STOP" in r.stdout and "relanzando" not in r.stdout


def test_train_deadline_in_future_is_ignored(box):
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=1, live_age=5, with_last=True)
    r = sup(box, "run", "--job", str(write_job(box, TRAIN_DEADLINE="2099-01-01 00:00")), "--dry-run")
    assert r.returncode == 0 and "vivo" in r.stdout and "plazo" not in r.stdout


def test_run_started_ignores_supervisor_files(tmp_path):
    run = tmp_path / "r"
    assert not lg.run_started(run)
    run.mkdir()
    for n in ("supervisor.log", "supervisor_restarts.txt", "train.log", "camera_resolution.txt", "STOP"):
        (run / n).write_text("x")
    (run / "rl_iterations.csv").write_text("")           # vacío: aún sin datos
    assert not lg.run_started(run)
    (run / "rl_iterations.csv").write_text("schema_version,iteration\n")
    assert lg.run_started(run)
    assert lg.run_started(make_run_with(tmp_path / "r2", "run_config.json"))
    assert lg.run_started(make_run_with(tmp_path / "r3", "checkpoints/"))


def make_run_with(run: Path, name: str) -> Path:
    run.mkdir()
    (run / name).mkdir() if name.endswith("/") else (run / name).write_text("{}")
    return run


def test_session_up_accepts_run_with_only_supervisor_log(box):
    run = box.root / "visuomotor_core/outputs/runy"
    run.mkdir(parents=True)
    (run / "supervisor.log").write_text("x\n")
    env = dict(box.env)
    r = subprocess.run(["bash", str(box.root / "tools/sim/rl_sim_session.sh"), "up", "--run", "runy", "--dry-run"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    make_train_run(run, last_iter=1)                       # ya con CSV de iteraciones: sin --resume se niega
    r = subprocess.run(["bash", str(box.root / "tools/sim/rl_sim_session.sh"), "up", "--run", "runy", "--dry-run"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "ya existe" in r.stderr


def test_supervisor_resumes_only_with_saved_state(box):
    # Run iniciado (CSV) pero sin last/ ni checkpoints: no hay de dónde reanudar; la regla de --resume no cambia
    make_train_run(box.root / "visuomotor_core/outputs/runx", last_iter=1, live_age=5)
    r = sup(box, "run", "--job", str(write_job(box)), "--dry-run", env_extra={"STUB_PROC_COUNT": "0"})
    up = [l for l in r.stdout.splitlines() if "rl_sim_session.sh up" in l and l.startswith("+")]
    assert len(up) == 1 and "--resume" not in up[0]


def test_lock_not_inherited_by_background_children(tmp_path):
    """Reproduce el bug del NEXT_JOB: un hijo de larga vida (servidor tmux) heredaba el fd 9 y retenía el lock."""
    lock = tmp_path / "lock"

    pidfile = tmp_path / "child.pid"

    def kill_child():
        # Solo el hijo de esta prueba, por su PID (nunca por nombre)
        if pidfile.exists():
            subprocess.run(["kill", pidfile.read_text().strip()], check=False, stderr=subprocess.DEVNULL)
            pidfile.unlink()
            time.sleep(0.3)

    def second_lock_ok(redirect: str) -> bool:
        script = (f'exec 9>"{lock}"; flock -n 9 || exit 9; '
                  f'sleep 30 {redirect} & echo $! > "{pidfile}"; sleep 0.3; exec 9>&-')
        holder = subprocess.run(["bash", "-c", script], timeout=20)
        assert holder.returncode == 0
        return subprocess.run(["flock", "-n", str(lock), "true"]).returncode == 0

    try:
        assert second_lock_ok("") is False             # patrón viejo: el hijo retiene el lock
        kill_child()
        assert second_lock_ok("9>&-") is True          # patrón nuevo: el lock se libera al soltar el supervisor
    finally:
        kill_child()


def test_supervisor_launches_with_lock_fd_closed():
    text = (SIM / "rl_supervisor.sh").read_text()
    assert 'else "$@" 9>&-; fi' in text and text.count("9>&-") >= 6
