#!/usr/bin/env python3
"""T7 and the red shears: the simulated trials next to the real ones. The same measures for both, from the pose of the arm and the place of the tool: how far from the middle of the tool the centre of the picture
falls on the table, and how far the camera is from it.

    python3 experiments/celda_xarm5/2027-01-01_real_model_T7/analyze.py            (the ROS 2 container: the repository is /ros)
Writes results.json, results.txt and real_and_simulated.png.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "tools/sim/celda_xarm5"), str(REPO / "visuomotor_bringup/visuomotor_bringup")]
import december_wrist as D  # noqa: E402

K = np.array([[606.7596, 0, 321.98941], [0, 606.4768, 254.71593], [0, 0, 1]])
NEAR = 0.35                                                                   # m: the camera as close as at the end of the real demonstrations (0.21 to 0.28), or almost
TOOL = REPO / "datasets/scans/tijera_poda/refinado_v10"


def shape():
    """Points of the shears around their middle, lying on each side with no turn."""
    V = np.array([list(map(float, x.split()[1:4])) for x in (TOOL / "visual.obj").read_text().splitlines() if x.startswith("v ")])[::5]
    V, out = V - (V.min(0) + V.max(0)) / 2, {}
    for k, r in enumerate(json.loads((TOOL / "rest_poses.json").read_text())["rest_poses"]):
        w, *v = r["rest_quat"]
        out[k] = V @ D.matrix([0, 0, 0], [*v, w])[:3, :3].T
    return out


def over(camera, tool, side, turn_deg, V):
    """Whether the centre of the picture falls inside the box that the tool takes up in it, with the camera close: the criterion of the real trials (real_trial_metrics.py), with the shape instead of the colours."""
    a = math.radians(turn_deg)
    X = V[side] @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]) + tool
    P = (X - camera[:3, 3]) @ camera[:3, :3]
    P = P[P[:, 2] > 0.02]
    if not len(P):
        return False
    u, v = K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2], K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]
    return bool(u.min() <= 320 <= u.max() and v.min() <= 240 <= v.max() and np.linalg.norm(tool - camera[:3, 3]) < NEAR)


def measure(xyz, quat, tool):
    C = D.matrix(xyz, quat) @ D.CAMERA
    ray = C[:3, :3] @ np.linalg.inv(K) @ [320, 240, 1]
    hit = C[:3, 3] + ray * (tool[2] - C[2, 3]) / ray[2]
    return 1000 * float(np.linalg.norm(hit[:2] - tool[:2])), float(np.linalg.norm(tool - C[:3, 3]))


def real(t, place):
    """A real trial as the simulated ones: time, flange, centre to tool (mm) and camera to tool (m)."""
    f = REPO / f"experiments/xarm5_real_trials/2026-12-14/trial_{t:03d}"
    P, tool = np.load(f / "tcp_pose.npy"), np.array([*place["middle_xy_m"], 0.030])
    m = np.array([measure(p[1:4], p[4:8], tool) for p in P])
    return np.c_[P[:, 0] - P[0, 0], P[:, 1:4], m], json.loads((f / "monitor.json").read_text())


def wilson(k, n):
    z, p = 1.96, k / n
    m, r = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * max(m - r, 0.0)), round(100 * min(m + r, 1.0))]


def simulated(V, *folders):
    """Trials of try_real_model.py, with their traces: time, camera (x, y, z), centre to tool (mm) and camera to tool (m). Of a trial that is in two folders, the first."""
    s, c = math.sin(E.A), math.cos(E.A)
    now, out = np.array([[0, -c, -s, E.CAM[0]], [1, 0, 0, E.CAM[1]], [0, -s, c, E.CAM[2]], [0, 0, 0, 1]]), {}
    for folder, line in [(f, x) for f in folders if (f / "trials.jsonl").exists() for x in (f / "trials.jsonl").read_text().splitlines()]:
        r = json.loads(line)
        if r["id"] in out:
            continue
        R = np.load(folder / f"traces/{r['id']}.npz")["rows"]
        cam = np.array([D.matrix(x[1:4], x[4:8]) @ (D.CAMERA if r["wrist"] == "december" else now) for x in R])
        ray = np.linalg.inv(K) @ [*R[-1, 25:27], 1.0]                           # where the tool is at the end: the gripper, which the model does not know, may have pushed it
        tool = cam[-1, :3, 3] + cam[-1, :3, :3] @ ray * R[-1, 27] / np.linalg.norm(ray) if R[-1, 27] * ray[2] > 0 else np.array(r["tool_xyz_m"])
        r["over_the_tool"] = over(cam[-1], tool, r["request"]["rest_pose"], r["request"]["yaw"], V)
        out[r["id"]] = r, np.c_[R[:, 0], cam[:, :3, 3], R[:, 28], R[:, 27]]
    return out


def table(rows):
    w = [max(len(str(r[k])) for r in rows) for k in range(len(rows[0]))]
    return "\n".join("  ".join(str(v).ljust(w[k]) for k, v in enumerate(r)) for r in rows)


def figure(places, trials, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, grey, tones = "#1f1e1b", "#8a8984", {"real robot": "#1f1e1b", "simulated, camera as in December": "#2a78d6", "simulated, the world as it is (mount and gripper)": "#eb6834"}
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": grey, "text.color": ink, "axes.labelcolor": ink, "xtick.color": grey, "ytick.color": grey})
    fig, axes = plt.subplots(1, len(places), figsize=(2.75 * len(places), 5.1), constrained_layout=True, sharey=True, squeeze=False)
    for ax, (t, p) in zip(axes[0], places.items()):
        S, middle = trials["shape"][p["side"]]
        a = math.radians(p["turn_deg"])
        red = (S[::4] - middle) @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + p["middle_xy_m"]
        ax.scatter(red[:, 1], red[:, 0], s=3, color="#d0312d", alpha=0.35, linewidths=0, zorder=1)
        for name, tone in tones.items():
            R = trials[name][t]
            ax.plot(R[:, 2], R[:, 1], color=tone, lw=2, zorder=3)
            ax.plot(R[-1, 2], R[-1, 1], "o", ms=9, color=tone, mec="white", mew=1.6, zorder=4)
        ax.plot(*trials["real robot"][t][0, [2, 1]], "s", ms=7, color=grey, mec="white", mew=1.4, zorder=2)
        words = " / ".join(f"{trials[n][t][-1, 4]:.0f}" for n in tones)
        ax.set_title(f"Trial {t}\n{p.get('note', '')}\n{words} mm", fontsize=10.5, loc="left")
        ax.set(xlim=(0.24, -0.24), ylim=(0.16, 0.90), aspect="equal")
        ax.grid(color="#e4e3df", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("to the left (m)")
    axes[0, 0].set_ylabel("away from the robot (m)")
    H = [plt.Line2D([], [], color=c, lw=2, marker="o", mec="white", ms=8, label=n) for n, c in tones.items()] + [plt.Line2D([], [], color="#d0312d", lw=0, marker="o", ms=5, label="red handles of the shears")]
    fig.legend(handles=H, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=10.5)
    fig.text(0.5, 0.0, "Paths of the camera seen from above. Numbers: at the end, from the centre of the picture to the middle of the shears (real robot / camera as in December / world as it is).",
             ha="center", va="top", fontsize=10, color=grey)
    fig.savefig(file, dpi=150, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    import cv2
    import experts as E
    from find_places import on_table, red
    sys.path.append(str(REPO / "tools/xarm5"))
    from real_trial_metrics import tool_under_center
    V, places = shape(), {int(k): v for k, v in json.loads((HERE / "real_places.json").read_text()).items()}
    for t, note in {38: "real one: on a cardboard", 40: "real one: on a cardboard", 41: "real one: on a printed board", 34: "real one: two pairs on the table", 16: "real one: two pairs on the table"}.items():
        places[t]["note"] = note
    sim = {"december": simulated(V, HERE / "run/december", HERE / "run_turned/december"), "today": simulated(V, HERE / "run_today/today", HERE / "run_today_2/today"), "today, 5 cm/s": simulated(V, HERE / "run_today_slow/today"), "today, gripper not drawn": simulated(V, HERE / "run_turned/unseen")}
    sim = {w: L for w, L in sim.items() if L}
    reals, out, rows = {}, {"real": {}, "summary": {}}, [("trial", "", "centre to tool (mm)", "camera to tool (m)", "over it", "done max")]
    for t, p in places.items():
        R, m = real(t, p)
        f = np.load(REPO / f"experiments/xarm5_real_trials/2026-12-14/trial_{t:03d}/tcp_pose.npy")
        cam = np.array([D.matrix(x[1:4], x[4:8]) @ D.CAMERA for x in f])
        reals[t], good = np.c_[R[:, 0], cam[:, :3, 3], R[:, 4:6]], over(cam[-1], np.array([*p["middle_xy_m"], 0.030]), p["side"], p["turn_deg"], V)
        same = tool_under_center(cv2.imread(str(REPO / f"experiments/xarm5_real_trials/2026-12-14/trial_{t:03d}/final.png")))
        assert good == same, f"trial {t}: the shape says {good} and the colours {same}"
        out["real"][t] = {"seconds": round(float(R[-1, 0]), 1), "centre_to_tool_end_mm": round(R[-1, 4], 1), "camera_to_tool_end_m": round(R[-1, 5], 3), "over_the_tool": good, "done_max": m["done_max"], "done_s": m["done_cross_s"],
                          "flange_end_m": R[-1, 1:4].round(4).tolist()}
        rows.append((t, "real", f"{R[-1, 4]:.0f}", f"{R[-1, 5]:.2f}", good, m["done_max"]))
        for w in sim:
            if t in sim[w]:
                r = sim[w][t][0]
                rows.append(("", f"simulated, {w}", f"{r['centre_to_tool_end_mm']:.0f}", f"{r['camera_to_tool_end_m']:.2f}", r["over_the_tool"], r["done_max"]))
    text = [table(rows), ""]
    for w, L in sim.items():
        A = [r for r, _ in L.values()]
        c = np.array([r["centre_to_tool_end_mm"] for r in A])
        good = [r["over_the_tool"] for r in A]
        cam, tool = np.array([R[-1, 1:3] for _, R in L.values()]), np.array([r["tool_xyz_m"][:2] for r in A])
        out["summary"][w] = {"trials": len(A), "over_the_tool": sum(good), "ci95": wilson(sum(good), len(A)), "not_over": [[r["id"], r["label"], r["centre_to_tool_end_mm"], r["camera_to_tool_end_m"]] for r, g in zip(A, good) if not g],
                             "centre_to_tool_mm": dict(zip(("median", "p90", "max"), np.percentile(c, [50, 90, 100]).round(0).tolist())), "said_done": sum(r["done_s"] is not None for r in A),
                             "gripper_pushed_the_tool": sum(r["tool_moved_mm"] > 10 for r in A), "stopped_by_contact_C31": sum(r["ended"] == "error C31" for r in A),
                             "trials_with_changed_orders": [r["id"] for r in A if r["made_room"]],
                             "camera_follows_tool_r": [round(float(np.corrcoef(cam[:, k], tool[:, k])[0, 1]), 3) if np.ptp(tool[:, k]) > 0.05 else None for k in (0, 1)], "orders": sum(r["orders"] for r in A), "orders_changed_to_keep_clear": sum(r["made_room"] for r in A),
                             "orders_slowed": sum(r["slowed"] for r in A), "closest_to_itself_mm": min((r["self_distance_mm"] for r in A if r["self_distance_mm"] is not None), default=None)}
        text.append(f"{w}: {json.dumps(out['summary'][w])}")
    (HERE / "results.json").write_text(json.dumps({**out, "trials": {w: [r for r, _ in L.values()] for w, L in sim.items()}}, indent=1))
    (HERE / "results.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    shape = {}
    for line in (HERE / "_reference/trials.jsonl").read_text().splitlines():
        r = json.loads(line)
        shape[r["request"]["rest_pose"]] = on_table(red(cv2.imread(str(HERE / f"_reference/images/{r['id']}_start.png"))), D.matrix(r["flange"][:3], r["flange"][3:])), np.array(r["tool_xyz_m"][:2])
    done = {t: p for t, p in places.items() if t in sim["december"] and t in sim["today"]}
    figure(done, {"shape": shape, "real robot": reals, "simulated, camera as in December": {t: sim["december"][t][1] for t in done}, "simulated, the world as it is (mount and gripper)": {t: sim["today"][t][1] for t in done}},
           HERE / "real_and_simulated.png")
