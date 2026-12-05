# Policy pipeline (ACT, pick and present)

All API facts here were checked in the installed sources: physicalai 0.4.1.dev26, physicalai-train 0.3.0, LeRobot 0.7.0. See `RECON.md` Q5 and Q6.

## 1. Calibrate both arms
In Physical AI Studio (`bin/start-studio.sh`, UI on :3000), add the follower and leader SO-101 and run the calibration for each. Copy the follower's calibration JSON into this repo's `config/` and set `arm.calibration`. Our waypoints are tied to this file's hash.

## 2. Record demonstrations
- Task: **"pick the brick and present it to the inspection camera"**. Episodes end with the brick held in view of the side camera.
- Place the brick on cells A1–B3 in rotation, so position varies. Never on C1–C3: those are the unseen test cells.
- Record 100 episodes. The order matters: the first 25 and first 50 become the smaller training sets.
- Cameras: **top and wrist only**, with the same names and placement as `pick.policy_cameras` in `cell.yaml`
  (default `[top, wrist]`). Do not add the inspection camera to the Studio environment: the robot loop opens it
  itself, for the presence check that ends the policy stage and for every look. `doctor` fails if an export's
  camera list differs from `pick.policy_cameras` and names the difference.
- **Before training, check the recording:** `scripts/start.sh dataset check <Studio dataset dir>` (several dirs to
  check that they match each other). It prints keep or DROP per episode with the reason: much shorter or longer
  than the median, gripper never closes, arm barely moves, camera frames missing or frozen, no task text,
  cameras in a different order. It deletes nothing: delete or re-record the dropped episodes in Studio, and keep
  the order (first 25 / 50 are the subsets). It reads the parquet with Studio's Python (`studio.python` in
  `cell.yaml`); images in the parquet and MP4 videos are both read. Measured on the 25 sim demos: all kept; on a
  copy with one episode broken per rule (images and MP4): exactly those 7 dropped, each with its reason.

## 3. Train on 25, 50 and 100 episodes
Studio's training API **cannot** select a subset of episodes: `jobs:train` has no episodes field (RECON Q11). Two supported routes:

**A. Studio datasets per subset (recommended: one command each, Studio exports `runtime.yaml`).**

```bash
scripts/start.sh studio datasets                       # note project id, dataset id, environment id
scripts/start.sh studio subset --project-id P --dataset-id D --episodes 25 --name present-25 --environment-id E
scripts/start.sh studio subset --project-id P --dataset-id D --episodes 50 --name present-50 --environment-id E
scripts/start.sh studio train --project-id P --dataset-id <present-25 id> --model-name act-25   # types the name to confirm
scripts/start.sh studio jobs --follow <job id>
scripts/start.sh studio models                         # note the model id
scripts/start.sh studio export --model-id M --environment-id E --device GPU --out exports/act-25
```

**Training ledger.** Every `studio train` is stored in the `training_runs` table: policy, dataset, episode count,
scenario mix (from the episodes' task texts), start. `studio jobs --follow <job>` (when the job ends) and
`scripts/start.sh studio ledger` (any time) add status, duration, model id and the final train loss from Studio's
metrics stream ("not reported by Studio" if it has none); `studio export` adds the export path; `eval policy
--arm real` adds the measured success (matched by `pick.policy_export`, else by `--checkpoint` = model name).
`report` prints all runs ("Training ledger") and draws `18_ledger_success_vs_demos.png` from them.

A remote training target (cloud GPU) costs money. `studio train` asks you to type REMOTE first, and Aryan decides.

**B. The library CLI in the Studio environment:**

```yaml
# act_25.yaml (repeat with 50 and 100 episodes)
model:
  class_path: physicalai.policies.ACT
data:
  class_path: physicalai.data.lerobot.LeRobotDataModule
  init_args:
    repo_id: local/second-look-present
    root: /abs/path/to/studio/datasets/<dataset dir with meta/info.json>
    episodes: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
    train_batch_size: 8
    data_format: physicalai
    val_split: 0.1
trainer:
  max_steps: 20000
  accelerator: auto
  devices: 1
```

```bash
physicalai fit --config act_25.yaml
physicalai export --policy physicalai.policies.ACT --ckpt_path experiments/lightning_logs/version_N/checkpoints/<best>.ckpt \
  --backend openvino --output_dir exports/act-25/exports/openvino
```

Notes:
- Normalisation statistics may be computed over all episodes, not just the subset (`datamodule.py:365-379`, not fully traced). Record this as a known caveat in the results.
- For a smoke test, use `--trainer.max_steps 50`. `fast_dev_run` writes no checkpoint.
- Cloud GPUs (if provided via Studio) can train the 100-episode model. The CLI subsets can run there too, if the dataset is uploaded.

## 4. Export layout and runtime.yaml
`exports/openvino/` contains `act.xml`, `act.bin` and `manifest.json`. The normalisation stats are inside the graph.

Studio's download with an environment (`/api/models/{id}/exports/openvino/download?environment_id=...&device=GPU`) adds `runtime.yaml`, which describes:
- the robot: `SharedRobot` wrapping `SO101`;
- the cameras: `SharedCamera` wrapping `UVCCamera`;
- the action source: `PolicySource` running `InferenceModel(export_dir, backend, device)`.

For a CLI export, copy that `runtime.yaml` next to `exports/`, or write one in the same shape. `config/cell.yaml`:

```yaml
pick:
  mode: policy
  policy_export: exports/act-100     # directory with runtime.yaml and exports/openvino
  policy_device: GPU                 # InferenceModel(device="auto") would mean CPU
  policy_cameras: [top, wrist]       # must equal the export's runtime.yaml cameras
```

Which process reads which camera (chosen from the pick mode, no manual setting):

| camera | policy pick | scripted pick |
|---|---|---|
| top (`views[top]`, `camera:top`) | frames through the policy runtime, which holds the device | opened by the loop (`cameras.top`) |
| wrist | policy runtime only | not used |
| inspection (`views[side]`, `camera:inspect`) | opened by the loop: presence check and looks | opened by the loop: looks |

`secondlook` reads that `runtime.yaml` with the following changes:
- It **replaces the robot with its own SO101 connection**, so there is one owner and telemetry works.
- It **unwraps `SharedCamera`** to the inner camera.
- It **checks the camera list** against `pick.policy_cameras` before anything moves.
- It sets the model device explicitly.
- It wraps every policy action in our safety filter.

### Other policies (SmolVLA, Pi0.5) and the task text
The same loader takes any Studio export: it builds whatever `runtime.yaml` and `manifest.json` name, with no ACT-specific code (a VLA export may hold several `.xml` files; that is fine). Whether a policy reads a task instruction is read from its manifest: a text-reading preprocessor (`hf_tokenizer`, `ov_tokenizer`, `new_line`, `pi05`, ...) means yes. ACT's manifest has none.

```yaml
pick:
  policy_task: pick the brick and present it   # passed to policies that read text; ignored (with a log line) for ACT
```

The dashboard's instruction box (Controls) is on only for a loaded policy that reads text. Otherwise it is greyed out with the reason, for example "Instruction off: the ACT policy takes no text ...". After a typed instruction runs once, automatic picks use `pick.policy_task` again.

## 5. Run and evaluate

```bash
scripts/start.sh run --arm real --pick policy --bricks 1
scripts/start.sh eval policy --arm real --plan config/trial_plan.csv --checkpoint act-25 --demos 25   # set pick.policy_export first
# repeat for 50 and 100, then
scripts/start.sh report      # 07_pick_vs_demos.png, 08_seen_vs_unseen.png
```

The policy stage ends when the side view's presence check sees the brick for `pick.present_seen_s` (3 s by default), or after `present_timeout_s`. Then a short scripted move goes to the exact `inspect` waypoint, so every inspection image is taken at the same pose.

## M8: smoke test in the simulator (done 2026-12-02, about 25 min of a 3 h time box)
The whole path, run once here on the MuJoCo SO-101 (`single_pick_place`, sim on port 18080):

| Step | Command | Result |
|---|---|---|
| Record 30 scripted demos (IK trajectories, cube at a random spot ±2/±3 cm, random yaw; 15 fps; wrist + overview 128×96) | `PYTHONPATH=src <studio venv>/bin/python scripts/dev/sim_record_demos.py --out work_sim/demos --episodes 30` | 30/30 kept, 5,900 frames (LeRobot v3, PNG images) |
| Train a tiny ACT on episodes 0–24 only (the library's `episodes` subset) | `<studio venv>/bin/physicalai fit --config config/dev/act_sim_smoke.yaml` | 15.5 M params, 1500 steps, 2 min 13 s on the RTX 3050, train loss 0.094 |
| Export to OpenVINO | `physicalai export --policy physicalai.policies.ACT --ckpt_path work_sim/act_smoke/.../epoch=4-step=1500.ckpt --backend openvino --output_dir work_sim/act_export/exports/openvino` | `act.xml`, `act.bin` (56 MB), `manifest.json` (letterbox 128×128) |
| Write `runtime.yaml` (SharedRobot to the sim, IPCamera to the sim's MJPEG, PolicySource on CPU) | `python scripts/dev/act_sim_runtime.py work_sim/act_export --device CPU` | Passes `secondlook`'s export validator |
| Drive the sim with physicalai's `RobotRuntime` | `PYTHONPATH=src <studio venv>/bin/python scripts/dev/act_sim_trials.py work_sim/act_export --trials 5` | **4/5 presented**: cube lifted to the inspect pose, gripper about 24 (closed on the cube). 225 ticks in 15 s (15 Hz). Trial 3 closed on nothing |
| Our robot loop with the policy pick | `.venv-robot/bin/secondlook --config work_sim/cell.sim.policy.yaml run --arm sim --pick policy --bricks 3` | The policy stage (about 10 s) ends by the presence stop at the inspect pose, then inspection, verdict and place. The cube goes to the bowl |

Both physicalai 0.4.0 (PyPI, `.venv-robot`) and 0.4.1.dev26 (Studio) load the export and return a (15, 6) action chunk.

**What the smoke test found and fixed** (DECISIONS #72–74):
- The presence stop fired on the arm itself.
- The grasp check passed an open gripper.
- The first brick's top look saw a different gripper opening.

**Not a policy result:** with the policy's grasps, the weak 12-image sim side model reads the held cube as unsure, so those bricks are rejected after re-looks. On site, train the inspection model on bricks presented by the policy, at the same inspect pose.

## Not run here
On the real arm, the policy has not been run. The runtime integration is unit-tested with a fake action source inside the real `physicalai.runtime.RobotRuntime` (`tests/test_arm.py`).
