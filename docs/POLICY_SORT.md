# Policy sort (task-conditioned ACT, station flow)

Status 2026-12-06 12:40: dataset recorded, policy trained (40k steps, loss 0.070) and exported; latency NPU 2.0 / iGPU 1.8 / CPU 33.2 ms per 60-step chunk. **Tested end to end on the real arm** (11:09–11:18): 5/5 centred bricks in the bowl the verdict asked for (good 0.198 → blue; defects 0.698, 0.938, 0.911 → pink; borderline 0.538 → green), policy sort median 17 s. Bricks shifted 2–3 cm are missed (the demos all had the brick in one spot).

## What it does
The station flow stays the same up to the verdict: the brick lies on the pick station, the side camera looks at it, and Anomalib gives a score and a label (GOOD / DEFECT / REVIEW when the score is within 0.5 ± 0.08). The scripted grasp and place are then replaced by **one learned policy that takes the verdict as its task**:

| verdict | task given to the policy | bowl |
|---|---|---|
| GOOD | `put the brick in the blue bowl` | blue |
| DEFECT | `put the brick in the pink bowl` | pink |
| REVIEW | `put the brick in the green bowl` | green |

That way the Anomalib output reaches the policy as a structured signal, as the challenge requires: PERCEIVE (side camera) → DETECT (Anomalib, iGPU) → REASON (ACT, conditioned on the verdict) → ACT (SO-101) → OPTIMIZE (OpenVINO, NPU).

## Dataset: `sort-bowls` (Physical AI Studio)
- 76 teleop episodes, 34,969 frames, 30 fps, cameras `top` + `wrist` (640×480).
- Each episode starts and ends folded at the rest pose, with the brick on the station.
- Tasks: blue 25 (ep 0–24, mean 16.0 s), pink 25 (ep 25–49, 17.2 s), green 26 (ep 50–75, 13.0 s).
- Rest pose (median of starts and ends) = waypoint `home_policy`: `[-40.9, -99.7, 100, -87, -98.3, 0.4]`.
- Action speed p95 `[60, 91, 94, 145, 54, 57]`, p99 `[101, 129, 138, 212, 90, 117]` units/s. The policy safety limits in `config/cell_policy.yaml` are set above p99 (`max_speed [110, 130, 140, 200, 150, 200]`). `config/cell.yaml` keeps the scripted limits.

## Task conditioning in ACT
ACT reads no text. physicalai's ACT does support multi-task datasets: it learns one embedding per task index (`encoder_task_embed`), and the export's `manifest.json` contains a `task_index` preprocessor that maps the task string to an index. The OpenVINO model input is `task_index` int64 `[1, 1]`, the output a chunk of 60 actions `[1, 60, 6]`.

The released physicalai 0.4.0 in `.venv-robot` has no `task_index` preprocessor, so the robot side runs from `.venv-policy` (same requirements, physicalai pinned to git `9cc1c87`). `secondlook.arm.export` counts `task_index` as a text-reading preprocessor, so `PolicySource.set_task()` is called before each sort.

## Training
`scripts/policy/act_sortbowls.yaml`: image size 224×224, chunk 60, n_action_steps 60, lr 1e-5, batch 16, 40,000 steps, on the Arc iGPU:

```bash
~/physical-ai-studio/application/backend/.venv/bin/physicalai fit --config scripts/policy/act_sortbowls.yaml \
  --trainer.accelerator xpu --trainer.strategy xpu_single --trainer.max_steps 40000
```
`--trainer.strategy xpu_single` is required; without it Lightning fails with "Device should be xpu, got cpu". About 5 it/s (0.6 it/s on the CPU).

## Export, benchmark, run
```bash
# OpenVINO export + runtime.yaml (Studio env "look", action source = PolicySource on NPU)
~/physical-ai-studio/application/backend/.venv/bin/python scripts/policy/package_policy.py <ckpt> act-sortbowls --device NPU
# pure inference latency per device, writes bench.json next to act.xml
~/physical-ai-studio/application/backend/.venv/bin/python scripts/policy/bench_policy.py runs/policy/act-sortbowls/exports/openvino/act.xml CPU GPU NPU
# real run
SECONDLOOK_PY=.venv-policy/bin/python scripts/start.sh --config config/cell_policy.yaml run --arm real \
  --pick policy --views side --bricks 1 --max-looks 1 --notes "policy test"
```
Smoke export (tiny model, not the final one): NPU 4.25 ms per call to the IR, 11.7 ms per full `InferenceModel` call including pre- and postprocessing. Final numbers go into `bench.json`.

## How a sort ends
The policy has no "done" output. `FoldedStop` (`secondlook/arm/policy.py`) stops the runtime once joints 1–3 have left the rest pose by more than 25 units and then stayed within 10 units of it for 0.7 s (minimum 4 s). Offline on a recorded episode it stopped at 5.7 s. The hard limit is `pick.policy_sort_timeout_s` (45 s). After the stop the arm parks at `home_policy`.

## USB bandwidth: cameras on demand
The top RealSense at 640×480 YUYV 30 fps (it offers no MJPG) and the side camera at 1920×1080 share USB bus 1. While the top camera streams, side frames arrive truncated (mostly green) and the empty-station check fails (presence 0.47 instead of < 0.04). In the station flow `PolicyPicker` therefore opens the policy cameras only for the sort (`cameras_on_demand`, 1 s warmup) and closes them before the next look. With them closed, side presence on the empty station is 0.000 again.

## Changed files
- `config/cell_policy.yaml` (new), `config/waypoints.yaml` (`home_policy`)
- `src/secondlook/core/config.py`: `pick.policy_tasks`, `pick.policy_sort_timeout_s`
- `src/secondlook/arm/export.py`: `task_index` counts as a text preprocessor
- `src/secondlook/arm/factory.py`: station flow uses the `before_pick` view
- `src/secondlook/arm/policy.py`: `FoldedStop`, `run_sort`, cameras on demand
- `src/secondlook/arm/robot_arm.py`: `policy_sort(task)`
- `src/secondlook/core/state_machine.py`: `_sort_station` calls the policy with the verdict's task

## Fixes found on the real cell (Sunday)
- **Presence check missed white and yellow bricks**: the grey difference against the empty station was 0.000. `presence_stat` now takes the largest difference over the colour channels, with a fresh empty reference and `presence_threshold: 0.015` (empty 0.000, white 0.036, yellow 0.097).
- **The look fired on the hand** that puts the brick down. The station loop now waits 2.5 s after a brick appears and checks again before the look (`core/runner.py`).
- **Cameras re-cabled**: device paths by USB port broke. Configs now use `/dev/v4l/by-id/...` (serial number), the policy `runtime.yaml` names the top camera by serial, and the side ROI was shifted 37 px to match the moved camera (empty station 0.000 again with the old reference).
- **Foreign-object rule**: a taped defect scoring 0.911 went to review because `scenes.foreign_score` was 0.9; raised to 1.5.
- **Tracking error on parking** (wrist_roll 15.8 > 15): `tracking_error_max` 25 in `cell_policy.yaml`.
- **Policy timeout**: once the policy hovered over the bowl without opening the gripper until the 30 s stage timeout; recover with `gripper open` and `waypoints play home_policy`.

## Open before the demo
- Check side presence with the arm parked at `home_policy` (the arm may be in the side view).
- Wrist roll differs between scripted home (95.7) and the recorded rest pose (−98): the first move swings the wrist.
- First run at 30 % speed (prompt appears once per new route).
