# Second Look: build spec

You are building the software for team **Joint Space**'s entry, **Second Look**, in the Intel Physical AI Challenge (European Robotics House, Zürich, hacking Fri Dec 4 22:00 to Sun Dec 6 15:30, 2026). Read this whole file before writing anything.

**Second Look** is an inspection cell: an SO-101 arm picks a Duplo brick, cameras score it for defects, and when the system is unsure it rolls the brick and looks again before dropping it in the good or defect bowl. A live dashboard shows every decision and its reason.

## 1. Mission and what "done" means

The goal of this build: everything that can be written and tested without the event hardware is finished and tested now, so that on site each remaining step is one command plus data collection.

You are working on Aryan's own laptop. The robot arm, the event cameras and the event laptop are **not** available here. So:

- Everything must run end to end here with a webcam, a mock arm and, where feasible, the MuJoCo simulated SO-101.
- Everything hardware-specific sits behind an interface with a mock implementation and a real implementation. The real one must be as complete as the installed libraries allow, and every part you could not execute here must be listed in `docs/ONSITE_TODO.md` with the exact command to verify it on site.

Why this matters: at the event there are 41 hours, mentors are only present Saturday 10:00 to 18:00 and Sunday 09:00 to 15:30, and a tired person debugging untested code at 3 a.m. is how teams lose. Untested code is worse than missing code, because it looks finished.

## 2. Ground rules

1. **Recon before code.** Milestone M0 is read-only. Do not guess library APIs. Where this spec names a class or function from `physicalai`, LeRobot, Anomalib or OpenVINO, treat it as a lead to confirm in the installed source. If the installed library disagrees with this spec, the library wins, and you record the difference in `docs/DECISIONS.md`.
2. **Never fabricate a measurement.** Every number shown on the dashboard, in a chart or in a doc comes from a logged run or a benchmark you executed. Data from the mock is stored with `source = "mock"` and every chart and dashboard view built from it carries a visible "MOCK DATA" label. Reference numbers from another team (section 4.4) are never displayed as ours.
3. **One owner of the serial port.** Only the robot loop process may open the servo bus. The dashboard, logger, twin and every tool that is not explicitly an arm tool must never open it. Nothing opens a serial port unless the user passed `--arm real`.
4. **No runtime network.** The event Wi-Fi may fail. No CDN links: vendor Chart.js and three.js into the repo. Models are loaded from disk. Nothing in the run path downloads anything.
5. **Do not copy the Ricotta Pi code.** Their repository (section 4.3) has no license file, so all rights are reserved. Read it to understand their approach, then write our own implementation. Using Intel's Apache-2.0 libraries as dependencies is fine.
6. **Do not disturb existing installs.** Treat `~/physical-ai-hackathon` as read-only. Do not run `sudo`, upgrade packages in shared environments, or change system settings without asking Aryan first. Create this repo's own virtual environments.
7. **Python versions.** Our own code must run on Python 3.11 and newer, because Intel's event environment is Python 3.11. Intel's `physicalai` runtime may need a newer Python (the reference team's robot package required 3.13). M0 finds out; if so, the `robot` extra gets its own environment with that Python and everything else stays 3.11-compatible.
8. **Small steps, verified.** Finish milestones in order. Each milestone ends with its acceptance commands passing, an update to `docs/STATUS.md`, and a git commit. Do not start a milestone while the previous one fails.
9. **Keep a resume file.** `docs/STATUS.md` always states: what is done, what is in progress, what is next, known issues. A new session must be able to continue from that file alone.
10. **Ask only when blocked.** If a decision is reversible, make it, record it in `docs/DECISIONS.md` with one line of reasoning, and continue. Stop and ask only for things that need `sudo`, cost money, or cannot be undone.
11. **Safety on the real arm.** Section 9 is mandatory, not optional polish.

## 3. Target hardware and software

Design for the event station. Aryan's laptop is only the development machine.

### 3.1 Event station (expected; based on the previous edition of this challenge at Junction 2026 and Intel's install package for Zürich)

| Item | Expected | Status |
|---|---|---|
| Laptop | Intel Core Ultra Series 3 (Panther Lake), 64 GB RAM, Intel Arc integrated GPU, Intel NPU | Stated in the challenge text |
| OS and env | Ubuntu 24.04, conda env `intel_dev_env`, Python 3.11 | From Intel's install package |
| Libraries | OpenVINO 2026.3, Anomalib 2.6.0, LeRobot with PyTorch XPU, Physical AI Studio | From Intel's install package |
| Follower arm | SO-101, 6 × Feetech STS3215, IDs 1 to 6, 1 Mbps half-duplex bus, USB adapter appearing as `/dev/ttyACM*` | Stated in the challenge text (model), rest standard for SO-101 |
| Leader arm | SO-101 leader for teleoperation, its own adapter | Junction provided one; confirm |
| Wrist camera | USB camera on the gripper (Junction: 800×600, 30 fps) | Junction kit; confirm |
| External cameras | Two: one top view, one for inspection; at least one is a RealSense D415 (used as a plain UVC colour camera, 1280×720) | Junction kit; confirm |
| Objects | Duplo bricks, two bowls, markers to draw defects | Junction kit; waiver mentions Duplo |
| Training | Cloud GPUs through Physical AI Studio | Junction provided; confirm |

Everything marked "confirm" is an assumption. The code must cope with a different kit by editing `config/cell.yaml` only (section 6.2).

### 3.2 Development laptop

Ubuntu 24.04, NVIDIA GPU plus Intel iGPU, **no NPU**, one webcam. `~/physical-ai-hackathon` (created earlier by `seed/setup/setup_hackathon.sh`) contains:

- `physical-ai-studio/` (Studio, branch `main`; backend venv has torch, lerobot, physicalai, physicalai_so101_plugin, physicalai_mujoco_plugin, openvino, mujoco)
- `physicalai/` (Intel's runtime repo, tag `physicalai-mujoco-plugin-v0.5.0`)
- `envs/sim` (MuJoCo SO-101 sim, pins `physicalai-mujoco-plugin~=0.5.0 mjviser==0.0.14 mujoco==3.17.0`)
- `envs/vision` (Anomalib ~2.7, which is **not** the event version)
- `bin/start-studio.sh` (UI on :3000, backend on :7860), `bin/start-sim.sh` (simulated SO-101: `physicalai-mujoco start --profile so101 --scene conveyor_sort`, viewer :9090, camera streams at `:8080/cameras/{wrist,overview}/mjpeg`), `bin/conveyor-demo.sh`, `bin/verify.sh`

If that folder is missing, say so in `docs/RECON.md` and continue with what can be done.

## 4. What already exists

### 4.1 Seed files (in `seed/`, written and tested earlier; move them into the package and keep their tests passing)

| File | What it is | Tested how |
|---|---|---|
| `seed/sorter/decision.py` | Pure decision rules: GOOD, DEFECTIVE, ROTATE, REGRASP | `test_decision.py`, 7 tests pass |
| `seed/sorter/sorter.py` | State machine, mock world with a correct six-face model, mock arm, mock inspector with `side` and `top` views, OpenVINO inspector, CSV log | Runs; see 4.2 |
| `seed/sorter/test_decision.py` | Tests for the rules | Pass |
| `seed/hardware/so101_bus.py` | Feetech protocol from scratch (packets, checksum, sync read and write, register table) | `selftest` passes against rustypot packet vectors. Never run against real hardware |
| `seed/hardware/so101_physics.py` | Forward kinematics by hand compared with MuJoCo, gravity torque per joint against stall torque | Ran in `envs/sim` |
| `seed/viz/arm3d.js`, `seed/viz/cell.js` | three.js (r128) SO-101 schematic with joint hierarchy, poses and min-jerk motion | Rendered in a browser |
| `seed/design/dashboard_v2.dc.html` | The approved dashboard design: layout, colours, panels. Reference only, it is not a standalone page | Visual reference |
| `seed/setup/*.sh` | The install and verify scripts for the development laptop | Ran on this laptop: 15 passed, 0 failed |

`so101_bus.py` is a learning and debugging tool. The robot loop must use the event stack's own driver (through `physicalai` or LeRobot), not this file.

### 4.2 The face model you must keep

A brick has six faces. Picked from above in a parallel gripper and seen by a side camera at right angles to the wrist-roll axis:

- the **front** and **back** are visible, one at a time, by rolling the wrist 180°
- the two **jaw** faces are covered by the gripper jaws and rotate with the brick, so they are never visible
- the **studs** face the gripper palm
- the **bottom** points along the roll axis, away from the wrist

A top camera sees only the studs, and only while the brick lies on the table. So the two views together cover **3 of 6 faces** (studs, front, back). This limit is stated openly in the docs and the dashboard; do not hide it.

Regression check for the mock, run as `python seed/sorter/sorter.py --mock --bricks 300 <flags>` (CPython 3.11 or 3.12, default seed):

| Flags | Defects caught |
|---|---|
| `--max-looks 1` | 26 / 129 |
| `--require-faces 2` | 45 / 129 |
| `--top-camera --require-faces 3` | 67 / 129 |

### 4.3 The reference team (read, do not copy)

`https://github.com/emiliodallatorre/hackjunction2026-intel` placed second at Junction 2026 on the same challenge. Clone it into a scratch folder outside this repo for reading. What they did:

- **Policy:** π0.5 fine-tuned on 316 teleoperated demos recorded in Physical AI Studio, split into three instructed tasks: present a brick for inspection (192), place in the yellow dish (65), place in the orange dish (59). Trained on cloud B200 GPUs.
- **Inspection:** PatchCore (WideResNet-50, layers 2 and 3, coreset ratio 0.1, 256×256) on 181 good images plus 20 empty-scene images; test set 45 good, 57 defective, 5 empty. A separate USB webcam at 1280×720 with exposure, gain, white balance and focus locked and a fixed ROI crop. A pixel-difference presence check against an empty-scene reference before scoring.
- **Runtime:** Intel's `physicalai` library. Leads to confirm: `physicalai.config.Config.load("runtime.yaml")` then `.instantiate(expected_type=RobotRuntime)`; `physicalai.runtime.RobotRuntime` with `run(duration_s=..., stop_event=..., return_to_initial_state=False)`; `runtime.action_source.set_task(...)`; `runtime.robot.get_observation().joint_positions`; `runtime.robot.send_action(positions, goal_time=...)`; `physicalai.robot.connect`. A Studio export contains `runtime.yaml` and `exports/openvino/`. Their `runtime.yaml` shows joint values in `unit: normalized`, not degrees.
- **Stage ends:** the presentation stage ended when the inspection camera saw a brick continuously for 3 s; placement ended on a gripper open-after-close heuristic.
- **Cameras in the export:** Studio exports cameras wrapped in `physicalai.capture.SharedCamera`, which captures in a publisher subprocess and shares frames over iceoryx2. On their hardware that failed to start, and they rewrote the export to plain `UVCCamera`.
- **Environments:** Anomalib and `physicalai` have conflicting dependencies (jsonargparse), so training tools and robot runtime need separate environments. The runtime inspector needs only OpenVINO, OpenCV and NumPy.
- **Studio REST API:** Studio serves an API at `http://localhost:7860/api` with its OpenAPI spec at `/api/openapi.json`. They used it to list datasets with episode counts per task, list models and exports, and launch and monitor training jobs (`POST /api/jobs:train`, `GET /api/jobs`) instead of clicking through the UI. Leads for the training payload: `project_id`, `dataset_id`, `policy` (`act`, `smolvla`, `pi05`, ...), `model_name`, `max_epochs` or `max_steps`, `batch_size`, `export_backends: ["openvino"]`, `augment_images`, `training_target` (local or remote) and `remote_trainer_id`. Remote training starts paid GPU time immediately.
- **Camera lock:** their webcam reported stale values while auto mode was on, so "freeze what auto picked" did not work. Their lock let auto settle on the scene, then searched for fixed values that reproduce the auto image: focus by sweeping for the sharpest image inside the ROI, white balance by bisecting to the same blue/red ratio, exposure by bisecting to the same brightness under a cap (beyond about 33 ms the camera drops below 30 fps and moving bricks blur), gain for the rest. Re-applied every time the camera opens.
- **Inspection details:** inspection frames are full, uncropped frames in BGR at the trained resolution, taken once the brick is still; the inspector refuses to start if the camera does not deliver the configured resolution, since the ROI is in pixels; the ROI has a margin for pose variation; the "empty" images are taken in the real inspection setup, including the open gripper if it is in view; the presence check compares against the median empty image and measures the fraction of changed pixels.
- **Motion safety:** reset to a saved home pose by interpolating over about 2.5 s at 30 Hz, after holding still 0.5 s to let policy motion settle; skip the move when already within 10% of the pose; abort and hold the measured pose when a joint lags by more than 30% of the move (a likely collision), ignoring the first 10 steps while the gravity-loaded shoulder starts moving. SO-101 gripper positions are normalized to 0 to 100 and grow as it opens.
- **Policy-stage checks:** a Studio export (folder or zip, possibly wrapped in one top-level folder) is validated before any motion; presence polling starts only after the policy's first control tick; a placement ends when the gripper closes and then opens again by at least 15 units for 0.5 s.
- **Operator dashboard (NiceGUI):** auto cycle until switched off, "finish the current cycle then stop", immediate stop on Space or Esc (the policy stops and the arm holds its measured pose), a force-kill fallback, reset to home, a box to type a manual instruction for the policy, the live inspection camera with the ROI, the latest verdict with heatmap, counts, a table of every brick with a thumbnail, and a loud audio alert on a defect.
- **Presentation:** a browser slide deck with full-screen video clips, a shot list, and benchmark plots. Their phone footage was HEVC, which browsers cannot play, so they transcoded it to H.264.

What they left open, which this build closes:

| Their gap | Our answer |
|---|---|
| The "unsure" band existed but was set to 0; unsure results aborted or defaulted | ROTATE and REGRASP are executed by the arm |
| One view | Two views: studs from the top, front and back from the side |
| Threshold calibrated on the same images used for the reported metrics | Separate train, validation and test sessions |
| 316 demos, no evidence of how many are needed | Success rate measured at 25, 50 and 100 demos |
| Model-only latency with synthetic inputs | End-to-end timing per stage from real runs |
| No INT8 | NNCF INT8 attempted, accuracy re-measured, result reported either way |
| Benchmarks measured models alone, with synthetic inputs | Benchmark with real preprocessing, plus inspection latency while the policy runs |
| Studio API used by hand through curl notes | Our CLI wraps the API, so the 25, 50 and 100 demo trainings are one command each |
| A loud alarm on every defect | Keep it, plus the reason sentence and the face where the defect was found |

### 4.4 Their measured reference numbers (Core Ultra X9 388H, OpenVINO 2026.4.1; for sanity checks only)

| Model | iGPU | CPU | NPU |
|---|---|---|---|
| PatchCore, median latency | 54 ms | 110 ms | 182 ms |
| PatchCore, package energy per inference | 1.7 J | 4.4 J | 2.5 J |
| PatchCore, cold compile / cached | 1.5 s / 0.15 s | 0.66 s / 0.11 s | 17.1 s / 0.04 s |
| ACT (137 MB, 100-action chunk), median latency | 2.7 ms | 87 ms | 5.7 ms |
| ACT, package energy per inference | 69 mJ | 2.7 J | 157 mJ |

Two consequences for our design: the NPU needs static input shapes and a compiled-model cache, and its first compile takes many seconds, so every model is compiled and warmed before a run starts. And the NPU is **not** the fastest or lowest-energy device for PatchCore, so device placement is decided by our own benchmark (section 7.4), not assumed.

## 5. The system

### 5.1 One brick, start to finish

1. **Top look.** With the arm at home, the top view scores the studs of the brick on the table.
2. **Pick and present.** The arm picks the brick and brings it to the inspection pose (policy or scripted, section 8).
3. **Grasp check.** If the gripper closed further than it does on a brick, or the side view sees no brick, the verdict is REGRASP (at most 2 times, then the cycle is ABORTED and the arm goes home).
4. **Side look.** The side view scores the face toward the camera.
5. **Decide** with the rules in `decision.py`:
   - latest look found no brick → REGRASP
   - any look at or above threshold + margin → DEFECTIVE
   - highest score inside the unsure band and looks remain → ROTATE (roll 180°, look again)
   - unsure and no looks left → DEFECTIVE (an escaped defect costs more than a false reject)
   - fewer clean looks than `require_faces` → ROTATE
   - otherwise → GOOD
6. **Place** in the good or defect bowl, return home.
7. **Log and publish** one record with every look, score, timing and the reason sentence.

If the top look is already clearly defective, the arm still picks the brick but skips the side looks and places it in the defect bowl.

Default: `require_faces = 3` with both views (studs, front, back), `max_looks = 4`, roll step 180°.

### 5.2 Processes

- **Robot loop** (`secondlook run`): the only process that touches the arm and the cameras. Runs the state machine, the policy runner, the inspectors. Publishes events and JPEG frames; never waits for a consumer.
- **Dashboard server** (`secondlook dash`): subscribes, relays to browsers over WebSocket and MJPEG, serves the static front end. If it dies, the robot loop continues.
- **Logger**: a writer thread inside the robot loop that drains a queue into SQLite. Logging must never block the control loop.
- **Optional:** shadow twin, Metabase.

Transport between robot loop and dashboard: ZeroMQ PUB/SUB on localhost with a small high-water mark so slow subscribers drop messages instead of slowing the publisher. If you find a strong reason for a different transport, use it and record why.

### 5.3 Device placement

Each model's OpenVINO device is a config value. Planned starting point: policy on the iGPU, inspection on the NPU, control logic on the CPU. The benchmark in 7.4 measures all placements, including inspection latency while the policy is running, and the final placement follows the data.

## 6. Repository

### 6.1 Layout

```
second-look/
  BUILD_SPEC.md
  README.md
  pyproject.toml              package "secondlook", CLI entry "secondlook"
  config/
    cell.yaml                 the single file edited on site
    waypoints.yaml            recorded arm poses
    trial_plan.example.csv
  src/secondlook/
    core/                     decision, state machine, events, config loading
    arm/                      Arm protocol, mock, sim, real adapter, motion, waypoints, safety
    vision/                   frame sources, camera lock, ROI, presence, OpenVINO inspector
    inspect_train/            capture, dataset, train, export, calibrate, quantize, benchmark
    logging/                  SQLite schema and writer
    eval/                     trial plans, statistics, chart builders
    dash/                     FastAPI server, static front end, vendored JS
    twin/                     telemetry, gravity model, mirror twin feed
    cli.py
  tests/
  scripts/                    install_event.sh, start.sh
  docs/                       STATUS, RECON, DECISIONS, ONSITE_TODO, ARCHITECTURE, DATA_PLAN,
                              POLICY_PIPELINE, RUNBOOK, TROUBLESHOOTING
  metabase/                   optional
  data/  models/  runs/  reports/     git-ignored
```

### 6.2 `config/cell.yaml`

Everything station-specific lives here: serial ports, camera identities (stable `/dev/v4l/by-id/...` paths), resolution, locked camera controls, ROIs, model paths, device per model, thresholds and margins, decision settings, policy export path, pick mode, bowl assignment, safety limits.

Inspection is a list of **views**, so a different camera kit is a config change:

```yaml
camera_setup: three            # three | top_wrist | top_inspection
views:
  - name: top
    when: before_pick          # brick on the table
    frame_source: runtime:top  # frame comes from the policy runtime's camera (see M0 question Q3)
    faces: [studs]
    roi: null
    model: models/top
  - name: side
    when: held                 # brick held at the inspect waypoint
    frame_source: device:/dev/v4l/by-id/...
    faces: [front, back]       # one per look, 180 degree roll between looks
    roi: null
    model: models/side
```

- `three` (default): top camera (policy input and stud check), wrist camera (policy input), side inspection camera.
- `top_wrist`: no separate inspection camera. The held brick is lifted into the top camera's view at a second ROI.
- `top_inspection`: no wrist camera. The policy uses the top camera only.

Validate the file on load and fail with a message that names the bad key and what a valid value looks like.

### 6.3 Environments

- **Runtime env** (`.venv`, Python 3.11): numpy, opencv, openvino, pyyaml, pyzmq, fastapi, uvicorn, matplotlib, mujoco, pytest. Optional extra `robot`: `physicalai` and the SO-101 plugin at the versions found in M0.
- **Training env** (`.venv-train`, Python 3.11): `anomalib==2.6.0` with its OpenVINO extra, torch, nncf. This matches the event. Do not use the `envs/vision` 2.7 install for anything that produces a model.
- **Event laptop:** `scripts/install_event.sh` checks which runtime packages `intel_dev_env` lacks, prints the list, asks for confirmation, installs only those, and never upgrades or downgrades anything already installed.

A model exported in the training env must load in the runtime env. Test that.

### 6.4 CLI (one entry point, `secondlook`)

| Command | Purpose |
|---|---|
| `doctor` | Preflight: Python, packages and versions, OpenVINO devices, groups (dialout, video, render), serial ports, cameras, v4l2-ctl, config validity, model files, compile and warm every model. Pass, warn or fail per line, with the fix for each failure |
| `cameras list / preview / lock / roi` | Find cameras, show a live preview, lock controls, pick the ROI |
| `capture` | Save images for a view into a split and label |
| `inspect train / export / calibrate / quantize / bench / all` | The inspection pipeline per view |
| `waypoints record / list / goto / play` | Record and replay arm poses |
| `run` | The sorting loop. `--arm mock|sim|real`, `--pick policy|scripted`, `--bricks N` |
| `eval sort / eval policy` | Scored trials following a trial plan |
| `report` | Build every chart and `summary.md` from the database |
| `dash` | Dashboard server |
| `replay` | Re-publish a stored run to the dashboard with original timing |
| `up` | Start dashboard and robot loop together, after `doctor` passes |
| `relax` | Move home slowly, then disable torque (real arm only) |
| `home save / home go` | Save the current pose as home; move there with the reset procedure in 4.3 |
| `studio datasets / models / train / jobs / export` | Wrap the Studio REST API: list datasets with episodes per task, launch a training job from a saved payload template with a chosen episode subset, follow jobs, download and validate an export. `train` prints the full payload and waits for a typed confirmation before submitting, because remote training costs money |
| `studio fix-cameras` | Check a Studio export for `SharedCamera` wrappers and, if M0 shows they fail on this machine, rewrite them to plain `UVCCamera` with a backup |

## 7. Vision and inspection

### 7.1 Frame sources

One interface, several implementations: a V4L2 device opened by us, a frame taken from the policy runtime's camera (so a device is never opened twice), an MJPEG URL (the simulator's camera streams), a folder of images (tests and replay).

### 7.2 Camera tools

- **Lock:** read the camera's control list with `v4l2-ctl` and map the name variants (for example `exposure_time_absolute` and `exposure_absolute`, `white_balance_automatic` and `white_balance_temperature_auto`). Do not trust the values a camera reports while auto is on. Let auto settle with a brick at the inspection spot, store that reference image, switch auto off and search for fixed values that reproduce it (the method in 4.3, with an exposure cap that keeps the frame rate). Verify by comparing the locked image with the reference (brightness and colour within a small tolerance) and store the values in `cell.yaml`. Re-apply on every camera open, because controls reset when a camera is unplugged. If a control is missing, report it and continue.
- **Resolution check:** refuse to inspect if the camera delivers a different resolution than configured, because the ROI is in pixels.
- **ROI and preview:** serve a small local web page for preview and for drawing the ROI, with a numeric `--roi x,y,w,h` fallback. Do not depend on OpenCV windows: Anomalib pulls in `opencv-python-headless`, which has no GUI.
- **Empty images:** taken in the real inspection setup, with the open gripper at the inspect waypoint when the gripper is in view.
- **Capture:** burst capture while the operator turns the brick. Files go to `data/<view>/<split>/<label>/`, where split is `train`, `val` or `test` and label is `good`, `defect` or `empty`. Splits are separate capture sessions, never a random split of one session, because burst frames are near-duplicates and would leak. Optional brick ID and face in the file name.

### 7.3 Pipeline per view

1. **Train** PatchCore with Anomalib 2.6.0 on `train/good` (start from the reference team's settings in 4.3).
2. **Presence reference** from `train/empty`: pixel-difference statistic and threshold between empty and brick crops.
3. **Export** to OpenVINO IR. The runtime inspector reshapes to a static `1×3×256×256`, sets a model cache directory, and reads the outputs by name. Leads to confirm for 2.6.0: `pred_score` and `anomaly_map`.
4. **Calibrate** on `val` only: choose the threshold and the unsure margin, write them with the validation metrics into the model's `metadata.json`. Procedure: pick the threshold that gives zero missed defects on validation if one exists with a false-reject rate under 10%, otherwise the F1-optimal one; set the margin to the smallest value whose band contains every validation error, clamped to [0.03, 0.15]. Where brick IDs are present, also report the per-brick false-reject rate using the maximum score over that brick's looks, because every extra look is another chance of a false alarm.
5. **Test** on `test` only, never used for any tuning: AUROC, precision, recall, escaped defects, false rejects, each rate with a Wilson 95% interval.
6. **Quantize** with NNCF post-training INT8 using real crops for calibration. Re-run steps 4 and 5 on the INT8 model. If AUROC drops by more than 0.01 or the model fails on a device, keep FP16 and report the measured result. A negative result is still a result; never hide it.

`inspect all --view side` runs steps 1 to 6 and prints one summary table.

### 7.4 Benchmark

For each model, precision (FP16, INT8) and device available: cold and cached compile time, first inference, median and p95 latency over at least 200 iterations **with real preprocessing** on real crops. Package energy per inference from RAPL if `/sys/class/powercap` is readable; if not, record "not measured". A **concurrent** mode measures inspection latency on each device while the policy model runs at the control rate on the iGPU. A **sustained** mode runs each device for at least 100 s and reports the throughput change and peak package temperature, because the reference team saw the iGPU slow by about a quarter under sustained load. Report the control-loop duty cycle (p99 latency divided by the control period). Results go into the database and feed the dashboard chip map and the placement recommendation. If RAPL needs root, ask Aryan before using `sudo`.

## 8. Arm

### 8.1 Interface

Keep the `Arm` protocol from the seed (`home`, `present`, `rotate_wrist`, `place`) and add `telemetry()` and `hold()`. Implementations:

- **MockArm** (from the seed).
- **SimArm:** the same adapter as the real arm, pointed at the MuJoCo simulated SO-101, if M0 question Q4 shows the `physicalai` robot interface can connect to it. Time-box this to about two hours of effort; if it does not work, document why and move on.
- **RealArm:** built on the `physicalai` robot interface found in M0.

### 8.2 Motion

- **Waypoints** are recorded by teleoperation or by hand with torque off: `home`, `inspect`, `above_good`, `drop_good`, `above_bad`, `drop_bad`, and for scripted picking `above_pick`, `pick`. Store them in the robot interface's native units together with the calibration identity they were recorded under, and refuse to play waypoints recorded under a different calibration.
- **Moves** are joint-space minimum-jerk interpolations at the control rate with a per-joint speed limit.
- **Pick mode `policy`:** run the Studio-exported ACT policy through the `physicalai` runtime until the side view reports a brick continuously for a configured time, with a timeout. Then make a short scripted move to the exact `inspect` waypoint, so every inspection image is taken at the same pose.
- **Pick mode `scripted`:** the brick sits on a marked spot and waypoints do the whole pick. This is the fallback that guarantees a working demo if the policy is unreliable.
- **Roll and place** are always scripted, because the inspection pose and the bowls do not move.
- **Grasp check:** compare the gripper position after closing with two calibrated values (closed on a brick, closed on nothing). Gripper units are whatever the robot interface reports (0 to 100 for the SO-101 in the reference code); confirm in M0.
- **Home:** `home save` stores the pose; every run starts and ends with the reset procedure in 4.3, including its tracking-error abort.

### 8.3 Policy pipeline (documented, and smoke-tested if feasible)

`docs/POLICY_PIPELINE.md` covers: calibrate both arms, record "pick and present" demos in Physical AI Studio with varied brick positions, train ACT on the first 25, 50 and 100 episodes (find the supported way to select episodes in M0), export to OpenVINO, run through the runtime on the iGPU. If the simulator allows it, run this path once here with a tiny training run, to prove that an export loads and drives the simulated arm.

## 9. Safety on the real arm

- Clamp every command to the calibrated joint ranges. Limit the change per control tick.
- A watchdog aborts a move when the tracking error stays large or a stage exceeds its timeout.
- On any exception, Ctrl+C or abort: stop the policy, command the arm to hold its measured pose. Never disable torque automatically while the arm is raised; `relax` does that only after a slow move home.
- The first run of any new motion happens at reduced speed with a confirmation prompt.
- Print a reminder at start that a software stop is not a physical emergency stop.

## 10. Events and database

Event types: `run_started`, `stage_started`, `stage_finished`, `look`, `verdict`, `brick_finished`, `telemetry`, `frame`, `alert`, `run_finished`. Every event carries the run ID, brick number, monotonic and wall-clock time.

SQLite tables (one database per station, in `runs/`):

- `runs`: ID, start, config snapshot, git commit, source (`real`, `sim`, `mock`), arm mode, pick mode, policy checkpoint and demo count, device and precision per model
- `bricks`: verdict, reason sentence, looks used, re-grasps, max score, cycle time, ground truth and defect face when known, position cell, seen or unseen position
- `looks`: view, face, score, presence, latency, paths to the saved crop and heatmap
- `stage_timings`: stage name and duration per brick
- `telemetry`: downsampled joint positions, effort, temperature
- `benchmarks`: the rows from 7.4

Save each look's crop and heatmap as JPEG files so a replay can show them.

## 11. Evaluation and charts

- **Trial plan:** a CSV listing each trial's brick ID, ground truth, defect face and table position cell, with cells marked seen (used in demos) or unseen. `eval sort` walks the plan, tells the operator which brick to place where, runs the cycle and stores the truth with the result. `eval policy` does the same for pick-and-present only, per policy checkpoint.
- **Statistics:** Wilson 95% intervals for every rate; median and p95 for every timing.
- **`report` produces** (PNG sized for slides, plus the data as JSON, plus `summary.md`): sorting accuracy with interval, confusion matrix, escaped defects and false rejects, defects caught by face, score histogram with threshold and unsure band, one-look versus second-look comparison on the same bricks, pick success against demo count (25, 50, 100), seen versus unseen positions, time per stage, device and precision comparison.

## 12. Dashboard and twin

Follow `seed/design/dashboard_v2.dc.html` for layout and colours: header with run state, KPI strip with intervals, live pipeline strip, inspection camera with ROI and heatmap, face filmstrip, verdict card with the reason sentence, Intel chip map, arm health, time-per-brick chart, score distribution, recent bricks table. Plain HTML, CSS and JavaScript with no build step.

- **Mirror twin:** a three.js SO-101 (start from `seed/viz/arm3d.js`) driven by live joint angles. Each motor is coloured by measured effort. A table shows, per joint: angle, measured effort, **predicted gravity torque** as a share of stall torque, temperature.
- **Gravity model:** compute gravity torque from the SO-101 MuJoCo model at the measured pose (bias forces at zero velocity). Converting the robot interface's joint units to model angles needs the calibration; verify the mapping by comparing end-effector positions for a few poses, and write the check into a test.
- **Wording:** label these values "estimated". The servos have no torque sensors. Show share of stall, not newton-metres, unless a calibration has been done.
- **Telemetry on the real arm:** find in M0 whether load (register 60), current (69) and temperature (63) can be read through the same connection the robot interface holds. If yes, read them inside the control thread at 5 to 10 Hz. If not, show positions and predicted torque only, and list it in `ONSITE_TODO.md`. Never open a second connection for this.
- **Replay** drives every panel from a stored run. This is the fallback if the demo cannot run live.
- **Operator controls:** Start auto cycle, Finish after this brick, Stop now (also Space and Esc), Reset to home, a text box to run one policy instruction, and an alert sound on a defect with a mute switch. The dashboard sends these as requests over a separate localhost control channel; the robot loop validates each request against its current state and executes it. The dashboard still never opens the serial port or a camera. Stop now must reach the robot loop within 100 ms and make it hold the measured pose; if the robot loop does not respond within 5 s, `secondlook` offers a force-kill.
- **Brick history:** the recent bricks table shows a thumbnail of each look with its heatmap.
- A "MOCK DATA" or "REPLAY" badge is always visible when that is what is shown.

## 13. Milestones

Each ends with: acceptance commands pass, `docs/STATUS.md` updated, commit.

**M0. Recon (read-only).** Write `docs/RECON.md`: installed versions; file paths and signatures for every library entry point this spec names; answers to:

- Q1. Which `physicalai` version and plugins are installed, and do the names in 4.3 exist as described?
- Q2. What does a robot observation contain, in which units, and can extra servo registers be read through the same connection?
- Q3. How can our code get a frame from a camera that the policy runtime already holds, and how does `SharedCamera` behave here?
- Q4. How does Studio connect to the MuJoCo simulated SO-101, and can the same robot interface drive it from our code?
- Q5. What does a Studio export of an ACT policy contain, and how is its device chosen?
- Q6. What is the supported way to train on a subset of episodes?
- Q7. Anomalib 2.6.0: export call, output names, INT8 export options.
- Q8. Which OpenVINO version resolves for Python 3.11, and which devices does this laptop expose?
- Q9. Is RAPL readable without root?
- Q10. Which Python version does the installed `physicalai` require, and can the robot extra run in a Python 3.11 environment?
- Q11. Is Studio's REST API reachable when Studio runs here, and do the endpoints named in 4.3 exist? Save the OpenAPI spec to `docs/studio_openapi.json`. Can a training job be limited to a subset of episodes (for 25, 50 and 100 demos), or must each subset be its own dataset?

*Accept:* `docs/RECON.md` answers every question with evidence (path and line, or command output), or says "could not determine" with what was tried.

**M1. Core.** Package skeleton, environments, config loading and validation, seed code moved in, state machine with top and side views, events, SQLite writer, mock run.
*Accept:* `pytest` passes; `secondlook run --arm mock --bricks 300` with the equivalent settings reproduces the three rows of the table in 4.2 and writes a database; `secondlook doctor` runs.

**M2. Cameras.** Frame sources, lock, ROI page, preview, capture.
*Accept:* on this laptop's webcam: list, lock (verified by read-back), set an ROI, capture 30 images into each split.

**M3. Inspection pipeline.** Sections 7.3 and 7.4.
*Accept:* `secondlook inspect all --view side` on webcam images of any small object completes train, export, calibrate, test, quantize and benchmark on CPU and the Intel GPU, and `secondlook run --arm mock` then uses the exported model on live webcam frames.

**M4. Arm.** Motion, waypoints, safety, RealArm, SimArm if feasible, grasp check.
*Accept:* unit tests for interpolation, clamping, watchdog and hold-on-abort against a fake robot object; a full sorting cycle in the simulator if Q4 allowed it; otherwise the reason is documented.

**M5. Evaluation.** Trial plans, statistics, `report`.
*Accept:* `secondlook eval sort --arm mock --plan config/trial_plan.example.csv` then `secondlook report` produces every chart in section 11, each labelled as mock data.

**M6. Launch and docs.** `up`, `scripts/install_event.sh`, and the docs: `RUNBOOK.md` (Friday night step by step, each step with its command and its pass condition), `TROUBLESHOOTING.md` (serial port missing, permission errors, camera busy, controls not locking, NPU compile failure, shared-camera failure, arm sagging or overheating, policy never reaching the camera), `ARCHITECTURE.md` with diagrams, `DATA_PLAN.md`, `ONSITE_TODO.md`, and `SHOTLIST.md` (the clips to film on site for the backup video and the pitch: hero shot of the cell, a full one-take sorting run, a second-look catch of a back-face defect, the dashboard live, Physical AI Studio during training; note that phone video must be converted to H.264 to play in a browser).
*Accept:* a fresh clone into a temporary folder, following `README.md` only, reaches a passing mock run.

**M7. Dashboard and mirror twin.** Section 12.
*Accept:* `secondlook up --arm mock` shows a live run in the browser with the twin moving; Start, Finish after this brick, Stop now, Space and Esc each work and are covered by tests; `secondlook replay` reproduces a stored run; stopping the dashboard process mid-run does not stop the robot loop.

**M8 to M10, optional, only after M0 to M7 pass:** policy smoke test in the simulator (8.3); shadow twin (MuJoCo predicts effort, the difference to measured effort raises alerts for an empty grasp or a blocked arm, thresholds taken from a recorded calibration run); Metabase with a compose file and saved SQL for the main questions.

## 14. Priorities

If time runs out, this is the order of importance at the event, most important first: inspection and decision with a second look; reliable sorting; honest metrics; chip map with measured numbers; mirror twin; shadow twin. Build quality follows the same order: the first three must be the most tested parts of the repository.

## 15. Git

Private repository, intended remote `github.com/aksingh1608/second-look`. If no remote is configured, commit locally and tell Aryan. Never force-push. Never commit data, models, secrets or the reference team's files.

## 16. How to report

At the end of each milestone, write five lines: what was built, what was verified and how, what could not be verified here, decisions made, what is next. When everything is finished, give Aryan one summary: the commands to try first, the contents of `docs/ONSITE_TODO.md`, and anything in this spec that turned out to be wrong.
