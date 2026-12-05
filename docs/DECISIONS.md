# Decisions

Each entry is one decision with one line of reasoning. When the spec and the installed libraries disagree, the libraries win and the entry is marked **[spec diff]**.

## M0

1. **[spec diff]** `physicalai-so101-plugin` and `physicalai-mujoco-plugin` require Python ≥3.12, and Studio requires 3.13. The spec assumes the event's `intel_dev_env` is 3.11.
   - Our package code stays 3.11-compatible.
   - The `robot` extra (SO-101 driver) is marked as needing ≥3.12, and the real-arm adapter imports the plugin lazily, with a clear error that `doctor` reports.
   - The Python version on the event laptop is the first `ONSITE_TODO` item.
2. **[spec diff]** The dev laptop has no Intel GPU: OpenVINO's `GPU` here is an NVIDIA RTX 3050, and there is no NPU. All benchmarks store the full device name. "Intel GPU" acceptance items are run on the available `GPU` and listed in `ONSITE_TODO`.
3. **[spec diff]** `InferenceModel(device="auto")` resolves to `CPU` for OpenVINO. We always set the device explicitly from `cell.yaml`.
4. **[spec diff]** Studio's `runtime.yaml` wraps the arm in `SharedRobot`, which puts the serial bus in a subprocess. `RealArm` builds `SO101` directly in the robot-loop process instead, so that load, temperature and current can be read on the same connection (spec 12) and only one process ever owns the port.
5. **[spec diff]** `SO101.send_action` ignores `goal_time`. Speed limiting and minimum-jerk interpolation are therefore done entirely on our side, at the control rate.
6. **[spec diff]** Anomalib 2.6.0 caps jsonargparse below 4.47, while physicalai needs 4.50 or newer. Training and runtime stay in separate venvs, as the spec already says. The reference team used Anomalib 2.7.0 on Python 3.13; we pin 2.6.0 as the spec asks.
7. **Pins** for reproducibility:
   - `openvino==2026.4.1`, the same as the Studio venv and the reference team. A newer IR may not load on the event's expected 2026.3.
   - `mujoco==3.17.0`, the same as the sim. mujoco 4.x is known to break with this model stack.
8. **Frames.** The policy cameras are read inside the robot-loop process from the runtime's own camera objects. No other process opens a camera the loop uses. YUYV is the default pixel format, because MJPEG needs the system `libturbojpeg`, which is missing here.
9. **SimArm** uses `physicalai.robot.SharedRobot.attach(...)` against `physicalai-mujoco start`, which M0 verified works. Sim camera frames come from the simulator's HTTP endpoint (`/cameras/<name>/frame.jpg`).
10. **The dev venv uses uv's CPython 3.11.17.** The training venv uses CPU-only torch, because PatchCore does not backpropagate and the event has no CUDA.

## M1

11. The seed's `--mock` flags map to `secondlook run --arm mock --bricks 300` as follows. As in the seed, the top look counts toward `max_looks` and `require_faces`.

    | Seed flags | `secondlook run` flags |
    |---|---|
    | `--max-looks 1` | `--views side --max-looks 1 --require-faces 1` |
    | `--require-faces 2` | `--views side --max-looks 3 --require-faces 2` |
    | `--top-camera --require-faces 3` | `--views top,side --max-looks 3 --require-faces 3` |

    All three reproduce 26, 45 and 67 of 129. The spec defaults (`max_looks 4`, `require_faces 3`, both views) give 69/129 on the same seed.
12. **Mock grasp check.** It returns "unknown" and lets the side view report a missing brick. This keeps the seed's random-number stream unchanged; the real and sim arms use the gripper position.
13. **Event persistence.** Every event except frames is also stored in an `events` table, so `replay` can reproduce the original timing. Telemetry is downsampled to `logging.telemetry_hz` before it is stored.
14. **Crop and heatmap JPEGs** are encoded on the DB writer thread, not in the control loop. The look record carries their future paths.
15. **The mock clock.** By default the mock arm advances a simulated clock, so 300 bricks take about 1 s. `--realtime` makes moves take real time for the live dashboard.
16. **Shell environment.** The shell profile puts ROS Jazzy (Python 3.12) on `PYTHONPATH`. The pytest config disables ROS's plugins, `doctor` warns about the foreign path, and `scripts/start.sh` unsets it.

## M2

17. **The V4L2 source uses OpenCV's V4L2 backend.** OpenCV decodes MJPEG itself, so it does not need `libturbojpeg`. A grabber thread keeps only the newest frame, and `read_new()` waits for a frame exposed after the call, which avoids stale buffers after an arm move.
18. **Locked controls are applied after the first frame arrives.** Some UVC cameras reset controls when streaming starts. They are re-applied on every open and checked by read-back. A mismatch is logged and recorded, but the run is not stopped.
19. **Capture saves full frames.** The ROI is applied when a dataset is built, and the ROI in force at capture time is recorded in `data/<view>/manifest.jsonl`. A session ID can belong to only one split, which is enforced.
20. **Config edits are made in place** (`core/yaml_edit.py`) so that the comments in `cell.yaml` survive. Every edit is validated before it is written.
21. **Camera tools refuse `runtime:` sources.** No runtime runs inside a tool. They use the camera of the same name under `cameras:`, or an explicit `--source`.

## M3

22. **PatchCore is exported without Anomalib's post-processor** (`post_processor=False`). The IR outputs the raw `pred_score` and `anomaly_map`, and we choose the threshold and margin on val only. This removes any dependence on Anomalib's own normalisation statistics. Anomalib's pre-processor (resize to 256 and ImageNet normalisation) stays inside the graph; we feed RGB float [0, 1] NCHW.
23. **The margin is defined on the normalised scale** `0.5·raw/threshold`, so that spec 7.3.4's clamp [0.03, 0.15] keeps its meaning. Each view's band is mapped onto the global decision band, `s = T + (raw − t)·M/m`, clipped to [0, 1]. The decision rules stay a single pure function.
24. **Steps run in different environments.** Training, export and NNCF quantization run as subprocesses in `.venv-train` (`train_worker.py`). Calibration, test and benchmark run in the runtime env through the robot loop's own preprocessing and `OVModel`. A test checks that the training-env export loads in the runtime env.
25. **INT8 is NNCF `quantize` on the exported IR**, calibrated on real train and val good crops. It is kept only if the test AUROC drop is ≤ 0.01 and it compiles on every device. Otherwise the result is still written to `metadata.json["int8"]` with the reason.
26. **The benchmark** measures cold compile (empty cache dir), cached compile, first inference, and median/p95 over 200 iterations including preprocessing. Energy comes from RAPL only if readable, otherwise "not measured". Concurrent mode needs a policy IR (`--policy-xml`, or `pick.policy_export`); without one it reports "not measured".
27. **Dev data has no real defects or empty scene.** M3 ran on webcam frames of the room, with SYNTHETIC defects drawn on copies of the val/test good frames. `metadata.json` carries `synthetic_defects: true`, and the summary prints a warning. Presence detection is disabled when no `empty` images exist.
28. **`require_faces` is validated against the distinct faces the selected views can see.** Otherwise a side-only run loops front, back, front.
29. **Dev placement.** INT8 on CPU (p95 53.6 ms) was faster than the NVIDIA GPU through OpenCL (293 ms). This says nothing about the event's Intel iGPU and NPU; rerun `inspect bench` there.

## M4

30. **One control loop for scripted motion** (`arm/robot_arm.py`). Each step: min-jerk setpoints at `arm.control_hz`, then `SafetyFilter` (clamp to the calibrated range minus a margin, plus a per-joint step limit per tick), then `send_action`, then `get_observation`, then the `Watchdog`. The watchdog checks for sustained tracking error (the gripper is ignored, since it stalls on a brick) and a per-stage timeout. Any exception or Ctrl+C commands the measured pose (hold). Torque is only disabled by `secondlook relax`, after a slow move home and a confirmation.
31. **Policy pick runs inside physicalai's `RobotRuntime`.** Our `SafetyFilter` is installed as `on_action_ready`, and the watchdog and the presence stop as `on_tick`. Cameras come from the export's `runtime.yaml`, with `SharedCamera` unwrapped to the inner camera. The runtime is connected once and its cameras stay open, and the inspection views read them through `runtime:<camera>`.
32. **New motions on the real arm.** The first run of each from→to motion per calibration runs at `first_run_speed_scale` after a y/N prompt. The history is kept in `runs/motion_history.json`.
33. **Wrist roll.** It converts degrees to units through the calibration span (real) or the model range (sim). If the roll would leave the range, it turns the other way. The inspect waypoint keeps the roll near one end, so a 180° roll fits.
34. **The robot model is vendored** as a mesh-free SO-101 MJCF (`twin/so101_model`, Apache-2.0 from MuJoCo Menagerie), with the compiled inertials written in explicitly. It matches the original's forward kinematics exactly and gravity torques to within 6e-12 N·m. No download is needed at the event.
35. **Sim waypoints come from damped-least-squares IK** (`waypoints sim-generate`). The approach axis is the gripper frame's x axis. The site sits at the fixed jaw, so the pick target is 2 cm short of the cube centre. Measured in the sim: the gripper reads 25 closed on the cube and 0 on nothing; these values are in `cell.sim.yaml`.
36. **Sim stand-in for the operator.** `next_brick()` (sim only) puts the cube on the marked spot through the sim's `/objects` API before the top look.
37. **Dev sim artefacts:** `config/cell.sim.yaml`, `config/waypoints.sim.yaml`, and `scripts/dev/sim_capture.py`, which captures sim images for both views including empty scenes. The sim models are trained on 12 frames with synthetic defects. They are weak: the side model scores live crops in its unsure band, so sim bricks take 4 looks and are rejected by default. This exercises the second-look path but says nothing about accuracy.

## M5

38. **Mock `eval sort` builds its mock world from the trial plan**, so the plan's defect faces are the ground truth. On sim or real, the operator is prompted per trial, and the truth, cell and seen flag come from the plan.
39. **Mock `eval policy` uses an INVENTED success model** (`MOCK_POLICY` in `eval/trials.py`: 55/75/88% for 25/50/100 demos, ×0.8 on unseen cells). It exists only to exercise the report. Every row is stored with `source = mock`, and the chart badge says "invented success model". Real policy trials record success as "the side view saw the brick for `present_seen_s` and the grasp check did not report empty".
40. **The report is static PNGs** (1600×900, light), plus each chart's data as JSON and the numbers as tables in `summary.md`. The categorical palette is blue, orange, aqua; it passes CVD checks, but orange and aqua are below 3:1 contrast, so every mark carries a visible value label and the table view exists. Interactive hover belongs to the dashboard (M7). Benchmark charts name the hardware, never the hostname.
41. **"Score distribution" splits looks** by whether the face in view carries the brick's defect, rather than by brick truth. A defective brick's clean faces are correctly scored low.

## Spec v2 fixes

42. **[spec v2 rule 7]** `.venv-robot` (Python 3.12, extras `robot,dev`) runs the real-arm code path with `physicalai-so101-plugin`. `.venv` (3.11) stays the runtime for everything else, including the sim (`physicalai` core plus Zenoh supports 3.11). The test suite runs in both.
43. **Episode subsets are made as separate Studio datasets** (download, re-import, delete the tail episodes through Studio's own endpoint), because `jobs:train` has no episodes field (RECON Q11). The original dataset is never modified.
44. **[spec v2 7.2] The camera lock is a reference-image search** (`vision/camlock.py`). Auto settles, and the reference image is saved to `runs/camera_refs/`. Then the controls are searched in this order: focus sweep, exposure bisection under a cap (default 33 ms), gain if exposure falls short, white balance bisection on the correctly exposed image, an exposure touch-up. The result is verified against the reference (brightness ±6, blue/red ±0.06). If it does not reproduce the reference, nothing is saved. `--method values` keeps the direct method. Measured here: the webcam with its dynamic frame rate off cannot expose beyond one frame period, so at night the lock fails. Reported, not hidden.
45. **[spec v2 7.2] Resolution check.** Camera sources from `cell.yaml` open in strict mode and refuse a resolution different from the configured one. The inspector also refuses frames whose size differs from the trained frames (`metadata.json["frame_size"]`).
46. **[spec v2 7.4] Sustained benchmark.** `inspect bench --sustained-s 100` reruns each precision × device for at least the given time. It records throughput over the first and last 10 s and the peak package temperature, read from hwmon without root (Intel coretemp "Package id 0" or `x86_pkg_temp`; AMD k10temp Tctl). Every row also records p99 and the duty cycle, p99 / (1000 / `arm.control_hz`).
    - Measured here, 100 s each: no device slowed (CPU FP16 −2%, INT8 +14%, NVIDIA GPU +3 to +12%). Peak package 70 to 97 °C.
    - Duty cycle at 50 Hz: INT8 CPU 4.2, so an inspection spans about 4 control ticks. That is fine, because inspection runs between moves, never inside the motion loop.
47. **[spec v2 4.3/7.3] Presence check** = the fraction of pixels (128×128, light blur) that differ by more than 25 grey levels from the **median** empty image. The threshold is chosen on val. All three dev models were recalibrated: the sim thresholds are now 0.04 (top) and 0.03 (side); the webcam model has no empty images.
48. **Schema migrations.** New columns are added to existing databases on connect (`MIGRATIONS` in `logging/db.py`).
49. **[spec v2 4.3/8.2] Reset to home.** `home save` stores the pose. `home go`, and the start and end of every run, use `RobotArm.reset_home()`:
    - Hold still 0.5 s, then min-jerk interpolation over max(2.5 s, the speed-limited duration) at 30 Hz.
    - Skip when within 10% relative distance of the pose.
    - Abort and hold when a joint lags more than 30% of the move, ignoring the first 10 steps.
    - After an error the run ends holding the pose, and does not reset.
50. **[spec v2 4.3] Policy exports are validated before anything moves** (`arm/export.py`). A folder or zip is accepted, including one with a single wrapper folder and with zip-slip protection. The file must have `runtime.yaml` with a `PolicySource`, plus the IR `.xml`/`.bin` and `manifest.json`. Presence polling starts after the policy's first control tick.
51. **[spec v2 6.4] `secondlook studio`** wraps the Studio REST API (`studio.py`): `datasets` (episodes per task), `models`, `jobs [--follow]`, `train`, `subset`, `export`, `fix-cameras`.
    - `train` builds the payload from `config/studio_train_act.json`, prints it, and submits only after the model name is typed. A remote target also needs REMOTE typed, because it starts paid GPU time.
    - `subset` makes the 25- and 50-demo datasets as copies (DECISIONS #43).
    - `fix-cameras` rewrites `SharedCamera` to the inner camera and keeps a backup. M0 showed `SharedCamera` fails here with MJPEG (no libturbojpeg), so the rewrite is offered. The robot loop unwraps at run time regardless.

## Follow-up 1: decision logic (2026-12-02)

60. **Per-face median rule** (`decision.rule: per_face_median`, the default).
    - Every look records its face. Repeated looks of one face are aggregated with the median, and the verdict uses the maximum of the per-face medians.
    - An unsure face is re-looked (verdict RELOOK) up to `max_relooks_per_face` times (default 2). A face still unsure after its last re-look, or when `max_looks` runs out, means reject.
    - Before, `decide()` took the max over all looks, so one unsure reading could never resolve to GOOD, and the arm only ever rotated to other faces.
61. **How re-looks happen.**
    - The studs (top view) can only be seen before the pick, so they are re-looked then (another top image, no arm move). The pick still happens, and a still-unsure studs face is rejected.
    - A held face is re-looked after a small wrist wiggle (`relook_wiggle_deg`, default 8°, out and back), so the camera gets a fresh view of the same face.
    - The side face label only advances on ROTATE.
62. **Regression, mock, 300 bricks, default seed.** `legacy_max` still reproduces the seed table and stays selectable.

    | Settings | legacy_max | per_face_median |
    |---|---|---|
    | side only, 1 look | 26/129 | 26/129 |
    | side, 3 looks, 2 faces | 45/129 | 42/129 |
    | top+side, 3 looks, 3 faces | 67/129 | 64/129 |
    | spec defaults: top+side, 4 looks, 3 faces | 69/129, 13 false rejects | **62/129, 1 false reject** |

    Every defect on a visible face (studs, front, back) is caught under both rules (62 of 62). The legacy rule's extra 7 catches were jaw and bottom defects, which no view can see. They were caught by chance, from the same noisy readings that caused its 13 false rejects.
63. **Database.** `bricks.face_scores` (JSON: face → median, n, scores) and `bricks.relooks` are added by migration. The verdict events carry `face_scores` and the target face.
64. **[follow-up] Wiggle poses in the training data.** A re-look sees the face from a pose rolled ±`relook_wiggle_deg`, so good-brick train and val captures must include those poses. Otherwise a re-look of a good face can itself score unsure.
    - `capture --arm sim|real` steps the wrist through base, +w and −w, and tags each file `_pose-…`. Without `--arm` it prints this guidance for held-view good train/val captures.
    - `inspect wiggle-check` (also part of `inspect all`) scores the val and test good crops per pose on the decision scale. It reports PASS, FAIL or NO DATA (whether good bricks at the wiggle poses stay below the band's lower edge), and stores the result in `metadata.json`.
    - Shown in the sim: FAIL with base-only training (all 3 good crops at +8° in the band). After capturing 18 wiggle-pose train frames and retraining: PASS (max 0.40 and 0.39 against an edge of 0.42; 3 frames per pose, weak sim model).

## Follow-up 2: offline bundle (2026-12-02)

65. **`scripts/build_offline_bundle.sh`** writes `bundle/second-look-offline/` (git-ignored, about 380 MB). It contains:
    - python-build-standalone CPython 3.12.16, installed with `uv python install --install-dir … --no-bin`, so `~/.local/bin` is never touched. My first build without `--no-bin` created a stray `~/.local/bin/python3.12` link; it was removed.
    - Requirements compiled for `x86_64-manylinux_2_28` / Python 3.12.
    - All wheels, built with `pip wheel`, so sdists become wheels.
    - `git archive HEAD`, the installer, and SHA256SUMS.
66. **Both envs in the bundle use Python 3.12.** The robot env needs ≥3.12; the runtime code supports 3.11+. One interpreter keeps the bundle small, and the bundle does not depend on `intel_dev_env`.
67. **The no-network test is a Docker container, `ubuntu:24.04 --network none`.** Unprivileged user namespaces (`unshare -rn`, `bwrap`) are blocked by Ubuntu 24.04's AppArmor setting on this laptop. Switching the laptop's own networking off would also have cut this agent's connection. The container is a cleaner test anyway: no system Python, a fresh OS.

## Follow-up 3: device identity and precision labels (2026-12-02)

68. **OpenVINO `GPU` on this laptop is the NVIDIA RTX 3050 (discrete, through OpenCL), not an Intel GPU.** The AMD Vega iGPU is invisible to OpenVINO (RECON Q8 addendum). Every "GPU" number from this laptop is labelled with that full device name. None says anything about the event's Intel iGPU.
69. **Correction: the "FP16" model was FP32 until now.** Anomalib's export writes FP32 weights and the IR was never compressed. Every "FP16" row before 2026-12-02 01:39 was an FP32 model; this affects #29, #46 and the M3/M7 reports.
    - The export now saves FP16-compressed weights (`ov.save_model(..., compress_to_fp16=True)`). All three dev models were re-exported, recalibrated and re-quantized.
    - Benchmark rows now record `ir_weights` (element types in the file) and `exec_precision` (what the device computes in, from INFERENCE_PRECISION_HINT). On this laptop: CPU float32 for both IRs; NVIDIA GPU float16.
70. **FP16 PatchCore does not compile on this NVIDIA GPU** (a missing f16→f32 convert kernel for the 1536×3072 memory bank in OpenVINO's GPU plugin on NVIDIA OpenCL). FP32 did compile there. The benchmark keeps the row as FAILED, and the report and dashboard show it instead of dropping it. INT8 compiles and runs (292 ms median). The Intel iGPU at the event must be checked (ONSITE_TODO #3).
71. **Reports and the dashboard chip map use each view's latest benchmark session** (new `benchmarks.session` column). Before, "latest row per configuration" silently mixed rows measured on different model files. Current dev numbers (side view, 200 iterations with preprocessing): INT8 on CPU 60 ms median (p95 76); FP16 on CPU 122 ms (p95 139); INT8 on NVIDIA GPU 292 ms (p95 295); sustained 100 s within ±6%.

## M8: policy smoke test in the sim (2026-12-02)

72. **The presence stop is gated on the arm pose.** Pixel presence also fires on the arm itself: from the home pose, the side ROI already differs from the empty-scene image. So "presented" now means the brick is in view while the arm's body joints are within 15 units of the `inspect` waypoint (`PolicyPicker(pose_tolerance)`). Found by M8, where the policy was cut off after 1 s.
73. **The grasp check is "ok" only near the calibrated on-brick value**, within max(3, 30% of the brick-to-nothing gap). Anything else (closed on nothing, or not closed at all) is "empty". Before, an open gripper (60) counted as closest to "on brick" (25).
74. **Home always has the jaws open** (reset target and `home()`), so every top look sees the same arm. The first brick of a run used to see the home waypoint's gripper value (10) and scored 0.78 instead of 0.25.
75. **The sim stand-in for placing the brick** (`next_brick`) now runs in both pick modes (sim only).
76. **M8 artefacts.** The dev scripts and config are committed (`scripts/dev/sim_record_demos.py`, `act_sim_runtime.py`, `act_sim_trials.py`, `config/dev/act_sim_smoke.yaml`). The data, checkpoint and export stay in git-ignored `work_sim/`. M9 and M10 are skipped, as asked.

## Follow-up 4: dashboard v5 (2026-12-04)

77. **The dashboard follows `docs/design/dashboard_v5_reference.html`**: one fixed 1920×1080 screen scaled to fit the window (no scrolling), and five panels: camera, faces checked (the brick unfolded), decision, cycle timeline, and arm twin. The front end (`dash/static/`) was rewritten; the server, events, controls and replay are unchanged apart from 83–84. Screenshot: `docs/dashboard_v5.png` (mock run, brick 6 re-looked and rejected).
78. **Colour means one thing**: blue good, orange defect, grey unsure. The reference's orange Stop button and orange roll arrows would break that, so Stop is red and the arrows are neutral.
79. **Every value comes from events; anything else says so.** Where the reference shows a number we do not measure (decide() time, policy inference count, the effort of an arm that reports no load), the page says "not measured". Where an event lacks a value (model or device of a run joined late), it says "not reported". KPIs that need ground truth say "not measured" without it.
80. **Per-face readings are computed in the browser** from the look events, the same way as `decision.face_scores()`: the median of each face's present scores, with held looks dropped at a re-grasp. They match the robot loop's reasons (e.g. "median 0.569 of 3 looks"). The verdict message to browsers carries no `face_scores`.
81. **The timeline is built from stage durations.** Browsers get no `stage_finished`, so the running stage's length comes from the browser clock, and the last stage of a brick ends at its `cycle_s`. For a page opened mid-brick, the earlier decide() marks are taken from what the loop did next (relook, rotate, regrasp), because the snapshot keeps only the latest verdict.
82. **The twin is a 2D side view** of the same FK link positions (`twin/feed.py`), with a ring per motor: measured effort as an arc, the gravity estimate as a tick. The three.js view and the Chart.js charts are no longer loaded; the vendored files stay. The hottest servo temperature is shown in the twin's header when the servos report it.
83. **The mode comes from the robot loop.** `up` starts the dashboard 1.5 s before the robot loop, so the dashboard can miss `run_started` and adopt the run before its `runs` row exists (it showed "UNKNOWN SOURCE"). Now every control reply carries `mode` (real, sim or mock: the run's source), and the page asks for `status` after each snapshot and takes the label from it ("MOCK, idle"). REPLAY still comes from the replayed events, since a replay has no robot loop. Reporting the mode changes no control or decision logic.
84. **The snapshot carries every kept brick** (up to 200, was 30), so a page opened mid-run shows every earlier brick on the score axis.
85. **Known limit:** with no robot loop, the status query waits for the server's 5 s control timeout before the chip reads "Robot loop not answering". Left as is.

## M7

52. **The dashboard is FastAPI + one WebSocket**, plus MJPEG/JPEG frame endpoints and read-only `/media`, with plain HTML, CSS and JS. three.js r128 (with OrbitControls) and Chart.js 4.4.4 are vendored with their MIT licenses. The layout and colours follow `docs/design/dashboard_v2.dc.html`. No web fonts, since the event may have no network.
53. **The mirror twin is drawn through link positions** that the dashboard process computes with FK on the vendored MuJoCo model (`twin/feed.py`). The seed `arm3d.js` uses its own schematic joint conventions, and guessing signs and offsets against the model would be fragile. Motors are coloured by measured load when the robot reports it, otherwise by the ESTIMATED gravity share of stall. A live-sim test checks the unit mapping: the grasped cube lies within 4 cm of the FK jaw site at three poses.
54. **Operator controls go over a separate localhost REQ/REP channel** (`transport.control`). The robot loop validates every request against its state. Stop sets a shared Event, checked by every motion loop each control tick, by the real-time mock clock every 20 ms, and through physicalai's `RobotRuntime` `stop_event`.
    - Measured: stop to motion abort under 100 ms (tested); control round trip about 1 ms.
    - If the loop does not answer within 5 s, the dashboard offers a force-kill. It is limited to the PID the robot loop announced.
    - `secondlook stop` does the same from a terminal.
55. **`up` waits for Start by default** (`--autostart` to skip). Plain `run` and `eval` auto-start and exit when done. Every run starts and ends with the reset-to-home procedure, except after an error or Stop, when the arm holds instead.
56. **The browser gets strict JSON**: NaN and infinities are sent as null. Python's `json` writes a bare `NaN`, and the browser rejects the whole message. This was found by rendering the page in headless Chrome.
57. **A dashboard that starts after the robot loop adopts the running run from the database**, so the MOCK DATA or LIVE badge is right even when it missed `run_started`. Replays show "REPLAY", or "REPLAY · MOCK DATA" for a replayed mock run, and disable the controls.
58. **Inspection images reach the dashboard as JPEG "frame" events**, composed off the control thread by `FramePublisher`: the full frame, the ROI box, and the heatmap inside it. Mock looks have no camera image, so a labelled MOCK placeholder is drawn instead. Frames are not stored; replay shows the stored crop and heatmap files of each look.
59. **The policy instruction box** calls `runtime.action_source.set_task(text)` and then runs the policy stage once. It is accepted only in policy pick mode, when idle or stopped.

## Night queue (2026-12-04 / 05)

60. **Inspection model is a setting with a short allow-list** (`inspection.model`: patchcore, anomaly_dino). Dinomaly is refused: it needs ≥392 px inputs and returns a 392×392 map from 448 px, our crops and calibration are 256 px throughout, and it measured 812 ms per crop on CPU. Safer than plumbing a second input size through calibration and runtime overnight.
61. **EfficientAd not measured** (stopped, not refused by name in the probe): its first training downloads ImageNette (≈1.5 GB) into `./datasets` and teacher weights into `./pre_trained`; the download ran at 230 kB/s (≈1.8 h) here, and would compete with the sim tests. It stays off the allow-list until measured.
62. **Policy compile cache** goes through `CACHE_DIR` in the export's model init_args (physicalai's adapter passes kwargs to `compile_model`), in `<SECONDLOOK_OV_CACHE>/policy`, so startup-bench's cold/cached runs cover it without a new setting.
63. **RUNBOOK dry run executes what can run unattended** (mock arm, file cameras) and only parses the rest (ROI drawing, waypoint recording, real camera capture, minutes of training), with the reason printed per command.
64. **Job A 1+2 in one commit:** the review's items 1 (top view source from the pick mode) and 2 (policy cameras top and wrist only) change the same resolver (`resolve_source`), factory and doctor check; split commits would each leave the other half broken. `camera:<n>` and `runtime:<n>` now mean the same; the pick mode and `pick.policy_cameras` decide who opens the camera. Detect mode does not exist (1g not built), so "scripted or detect" is "not policy".
65. **Presence check reads the inspection camera directly** inside the policy tick: `V4L2Source.read()` returns the newest grabbed frame without blocking, so the control tick is not delayed. A missing fresh frame counts as "not presented".
66. **REVIEW is a bin mapping after decide(), not a new verdict inside it** (job B 1). decide() and its Verdict enum are unchanged; `core/bins.final_bin` maps a final DEFECTIVE to REVIEW when its max_score is inside the unsure band (read from the numbers, not the reason text) or at/above `scenes.foreign_score`. "Only X of Y required faces inspected" stays DEFECTIVE: the brief names only the two cases above. With `bins: 2` the verdict and reason are byte-for-byte as before (tested). Accuracy and caught count REVIEW as kept out of the good bin; false rejects count only the DEFECTIVE bin. Runs stored before the setting report as 2 bins.
67. **Loop timing is recorded in-process with one deque append per sample** (job B 2, `core/looptiming.py`): control period from the scripted move loop and the policy runtime's on_tick; a pause > 0.5 s between moves is not a period. Dropped frames are inferred from gaps between received frames (> 1.5 nominal periods), because OpenCV's V4L2 backend does not expose the driver's sequence numbers; HTTP snapshot cameras (sim) have no nominal rate, so their drops are "not measured". The load bench times the policy IR alone with random inputs of its declared shapes (no camera pre-processing) so it runs without the arm; "front end open" is the real dashboard process plus a headless Chrome, not a scripted HTTP client. The live-video requirement was already met (FramePublisher: own thread, ≤ 640 px, one image per look, drops instead of blocking); it is now tested, not changed.
68. **Ladder level is read from the config, not stored as a label** (job B 3): the highest level whose cumulative settings all hold; a config outside the ladder has no level and passes nothing. L0 sets require_faces 2 and max_looks 2 because the side view alone sees two faces (front, back) once each; L1 3/3; L2 the spec defaults (4 looks); L4 4/5 with the bottom view. **L5 is refused** rather than applied partly (night rule: the safer option): two of its three parts (detect-and-pick, shadow twin) were never built. A pass needs ten bricks without error in one run; passes from sim and mock are stored with their source but only real passes count for "highest level passed", which also requires every lower level passed.
69. **Sort one brick reuses the "finishing" state** (job B 4) instead of a new one: start one cycle with "finish after this brick" already set, so the loop's existing end-of-brick path stops it. **Analyze now** is accepted only in state idle (not stopped: a stop holds the arm mid-motion, possibly with a brick away from the camera); it runs on the loop's main thread like every other camera use, moves nothing, emits an `analysis` event and a frame, and is never stored as a sorted brick. An unknown view is accepted by the channel and refused by the loop with the list of views.
70. **Milestones read the database as it is; they measure nothing themselves** (job B 5): each number comes from the latest stored measurement of its kind (benchmark session, startup bench, loadbench policy case, latest run with sorted bricks, latest `eval sort`), and the snapshot keeps where it came from. Busy share per processor was only sampled live by the dashboard, so runs now store CPU busy from /proc/stat over the run; iGPU and NPU shares are our own inference time over sorted-brick time ("ours"), because their hardware counters are not read per run. The chart's inspection line is the side view's fastest measured device and precision.
71. **The website is a static React build inside the Python package** (job C): `web/` (React 19, TypeScript, Vite) builds into `src/secondlook/dash/web_dist/`, which is committed, so the event laptop needs no Node. The server serves it at `/` and at the nine page paths; the old page stays at `/classic`. Fonts (Inter, JetBrains Mono, latin subset), icons (lucide) and three.js are bundled; nothing loads from the internet. Live data comes from the existing `/ws` stream; new data the pages need comes from read-only endpoints in `dash/webapi.py` plus two additive event types (`loop_health` per brick, carrying the job B 2 timing summary and the ladder streak; the existing `ladder_pass`). **Keys**: Esc stops even while typing in the command box (it also leaves the box); Space stops everywhere except inside a text field, where it types a space (the safer reading of "Space stops on every page" that still lets an operator type a sentence). **Command box**: fixed list matched on the server first (works offline); unmatched text goes to Claude (`claude-opus-5-5`) only when `ANTHROPIC_API_KEY` is in the server's environment. That model rejects forced `tool_choice` (400), so the request uses `auto` with `disable_parallel_tool_use`, a `strict` tool schema and a prompt that asks for one call; no call = "not understood". The answer is validated like a local match, then the *browser* sends it through `/api/control` (Operator checks). `stop` is not in the model's list and a model answer naming it is refused. The SDK is an optional extra (`pip install -e .[assist]`); without it the box works with the fixed list. **Headless check states** come from a real mock run's events fed to the server (idle = empty database), so the check exercises real shapes, not invented data.
72. **Website data without new robot behaviour** (job C, pages 7 to 10). Alerts take cause, effect and fix per alert kind from the texts the loop already uses (`vision/camshift.KINDS` plus the loop's own messages); a scene alert counts as resolved when a later camera check passes, and that gap is the "time to fix". Acknowledge is kept in the browser only (localStorage): the safer option, because it changes nothing in the robot loop or the database. The Digital Twin draws the arm from the twin feed's joint positions (computed on the server from the MuJoCo model), not from a mesh model, so no new asset is needed; three.js loads only on that page. Analytics shows accuracy only for bricks with ground truth (trial-plan runs) and says "not measured" otherwise. `secondlook dataset check` now also writes its verdicts to `dataset_check.json` next to the database when `--json` is not given, so the Training page can show them; it still deletes nothing. The headless checker's overlap test now uses only the visible part of text inside scroll areas (rows scrolled out of view are hidden, not overlapping).
73. **Pre-event checks (2026-12-04)**. (1) No code routes a brick by its scenario: REVIEW comes only from a face still unsure after the re-looks or a reject at/above `scenes.foreign_score` (`core/bins.py`); the scenario only skips a blocked top look (container, occluded) and lowers the faces required by one. Tilted and occluded (and plain) go to REVIEW in the sim because the sim side model scores a face unsure (median 0.51 / 0.54 / 0.44); nothing changed. (2) The control rate is now 30 Hz by default (`arm.control_hz` in `cell.yaml`, `cell.sim.yaml` and the config default; was 50): the demos are recorded at 30 fps, and the step limits (`max_step`) still cover `max_speed` at 30 Hz (150 / 30 = 5 < 8). A loaded policy export's fps replaces it for the whole loop, scripted moves included (`arm/factory.adopt_policy_rate`); the run event, `/api/meta` and the top bar show the set rate and its source. The fake arm in loadbench uses the same RobotArm and rate. (3) The repo's SO-101 model is `so101_nomesh.xml` (no meshes; the STL files exist only inside `.venv-robot`'s installed package), so the 3D twin stays links and joints. (4) "UNKNOWN": the Operator starts in `idle`, and its change callback only fires on a change, so the first state was never sent, and a website started after the loop never heard any. The loop now announces its first state, the server asks `status` every 2 s (and takes the state from every control reply); no answer shows "NO LOOP". (5) Shipped `cell.yaml` set to L0 with `ladder apply L0`; the shown level is capped at the highest level passed on the same source plus one (`ladder.shown`). Tests that needed the top view now apply L2 to their own copy. (6) Processor bars show ours and other programs: CPU ours = CPU time of the robot loop and the dashboard (/proc/<pid>/stat, all cores); iGPU/NPU ours = our inference share; other = system counter minus ours, "not measured" without a counter.

