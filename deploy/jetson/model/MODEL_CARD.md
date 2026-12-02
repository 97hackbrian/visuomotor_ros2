# Model card — `train_real_v8x5_relative_ee_e400` (epoch 125)

**Status: evaluated on the physical xArm5 on 2026-11-30: 8/8 successes in the standard condition, 8/10 counting every recorded attempt (see "Physical xArm5 trials"). Lateral cells and 180 deg untested.**

| Item | Value |
|---|---|
| Dataset | `demonstrations_real_v8_xarm5_2026-11-27` (207 train / 23 held-out episodes) |
| Task | approach the pruning shears on the table from HOME3 (no grasp) |
| Action representation | `relative_ee` (UMI-style, relative to the current EE pose) |
| Quaternion convention | `home` (reference [0.9768, -0.0098, 0.213, 0.0207]) |
| Training | 400 epochs x 1327 steps, batch 64, lr 1.0e-04 warmup+cosine, EMA True, ColorJitter True |
| Held-out ADE / ADE executed / FDE | 10.0 / 6.0 / 17.4 mm (hold-pose baseline 14.8 / 8.5 mm; constant-velocity baseline 5.7 / 2.3 / 13.0 mm) |
| Held-out orientation error | 1.71 deg |
| Held-out done F1 / progress ratio | 0.76 / 0.98 |
| Replay (Jetson path, 23 ep.) command error | 10.4 mm mean, 20.2 mm p95, 1.81 deg |
| Auto-stop (replay, threshold 0.6 x 5 steps) | rate 87%, premature (> 1 s) 3, median delay 0.1 s, stop-to-goal 19.0 mm |
| Auto-stop on the calibration set (18 ep., threshold 0.6 x 5 steps) | rate 100%, premature (> 1 s) 1, median delay 0.15 s, stop-to-goal 18.0 mm |
| Recommended auto-stop | threshold 0.6, patience 5 steps |
| ROS 2 closed loop (simulated bridge) | direction cos sim 1.00, net displacement 72% of the demo (video replayed at demo speed: an integration check, not arrival accuracy), auto-stop True, bridge rejections 0 |

Files: `model.safetensors`, `config.json` (carries action representation and quaternion convention), `training_meta.json`. Report figure: `final_model_report.png`.
## Selection and verification (v8, 2026-11-28)
* Selected by behaviour on the 23 held-out demonstrations, not by loss: highest termination F1 of the 400-epoch run
  (0.761). Later epochs lowered FDE by only 0.4 mm while start-direction accuracy and termination F1 degraded; the
  held-out denoising loss rose about eightfold from epoch 10 (memorisation). Figures and numbers:
  `experiments/v8_policy_results/`; notes: `.agents/knowledge/20_v8_training.md` §6-8.
* Deployed inference path (offline replay, auto-stop 0.6 x 5) over 3 sampling seeds: within arm reach 18/18 stopped in
  every seed (1-2 stops > 1 s early); stop-to-goal median 14.6-17.9 mm, p90 29-33 mm, max 39-51 mm. The 5 held-out
  demonstrations that end beyond the arm's reach fail at every epoch (3 never stop).
* Same held-out demonstrations with the previously deployed v7 model (epoch 200): within reach only 7/18 stop (none of
  the 4 at +/-90 deg); window-level termination F1 0.26 [0.08, 0.42] vs 0.76 [0.61, 0.86] (95% CI, bootstrap over
  demonstrations).
* ROS 2 closed loop with the simulated bridge (episodes 7, 87 and 137, the last with the tool at 180 deg): 0 bridge
  rejections, auto-stop triggered, 20 Hz. It replays the demonstration video at its own speed, so it checks the chain
  and the direction, not arrival.
* Provenance: `visuomotor_core/outputs/train_real_v8x5_relative_ee_e400/checkpoints/epoch_125`, frozen dataset
  `demonstrations_real_v8_xarm5_2026-11-27`. SHA-256 of `model.safetensors`: `a8beb9af30561c055e599b2547a639510da231b9924e0a7a619647f303d501b9`.

## Physical xArm5 trials (2026-11-30)
* Success: automatic stop within 5 cm over the tool, with no intervention.
* Standard condition (attempts 3-8, 15 and 16; cells c5 0, c8 0, c8 +90, c2 -90 and c2 +90; normal and fast flows):
  8/8 (Wilson 95% CI 68-100%).
* Every recorded attempt: 8/10 (49-94%). The two failures (17 and 18) started with the shears held by hand: done
  peaked at 0.40 and 0.02, and the watchdog (45 s) or a driver error (41.9 s) ended them.
* Untested: the lateral cells (1, 3, 4, 6, 7, 9; the v7 model failed at c7) and the tool at 180 deg.
* Details: `experiments/xarm5_real_trials/2026-11-30/NOTES.md`.

## Deployment requirements (see deploy/jetson/README.md)
* Same D435i on the flange, image upright at HOME3; camera parameters from `d435i_camera_params.yaml`, the same file
  used to record the demonstrations.
* Jetson parameters unchanged (`jetson_policy_params.yaml`: 5 DDIM steps with CUDA Graph, `quaternion_hemisphere:
  auto`, `cv2_area`, auto-stop 0.6 / 5). `config.json` is identical to the v7 model's, so the measured latency
  (~69 ms) should hold; re-check with `benchmark_jetson.py --steps 5`.
* Code: `git pull` and rebuild the Jetson image: the bridge needs the wrist range +/-177 deg with `clamp_yaw_near`
  (commit cc8e6ca). The box (x <= 0.70, |y| <= 0.35, r <= 0.70 m) and the 97% reach come from the mounted
  `visuomotor_bringup/config/xarm5/xarm5_real_params.yaml`.
* Before arming, compare the camera view at HOME3 with `home3_reference_view.png` (from the v8 demonstrations).
* Dry-run first, then armed at 5 cm/s with the floor watchdog (flange z >= 0.15 m). Test the new box edges slowly and
  avoid the 6 cell x orientation combinations without a reachable final view (4-180, 7-+90, 7-180, 8-180, 9--90, 9-180).
