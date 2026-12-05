# M0 Recon (read-only)

Date: 2026-12-01. Machine: Aryan's development laptop. Nothing outside the scratchpad was modified. The only commands executed were read-only inspection, dependency *resolution* (`uv pip compile`, nothing installed), a short SharedCamera test on the webcam, and a short headless run of the MuJoCo simulator.

Path abbreviations used below:

| Short | Path |
|---|---|
| `SP` | `~/physical-ai-hackathon/physical-ai-studio/application/backend/.venv/lib/python3.13/site-packages` |
| `BE` | `~/physical-ai-hackathon/physical-ai-studio/application/backend/src` |
| `LIB` | `~/physical-ai-hackathon/physical-ai-studio/library/src/physicalai` (physicalai-train, editable install) |
| `REF` | scratch clone of `emiliodallatorre/hackjunction2026-intel` (outside this repo, read only, never copied) |

## 0. Machine and installed versions

- **CPU and accelerators:** AMD Ryzen 5 5600H. GPUs: NVIDIA RTX 3050 Mobile (dGPU) and AMD Vega (iGPU). **There is no Intel GPU and no Intel NPU.** The spec's "Intel iGPU" on the dev laptop is wrong: `lspci` shows NVIDIA and AMD only, and `/dev/accel` does not exist.
- **Memory and disk:** 14 GB RAM, 200 GB free.
- **Groups:** the user is in `dialout`, `video` and `render`.
- **Camera:** one webcam, HP TrueVision HD (`/dev/v4l/by-id/usb-DLEQNA1THFGICP_HP_TrueVision_HD_Camera_0001-video-index0` → `/dev/video0`). Formats are YUYV up to 640×480 and MJPG up to 1280×720, all at 30 fps.
- **Tools:**
  - Python: system 3.12.3; uv has 3.11.17 and 3.13 available.
  - uv 0.13.9, node v24, and `v4l2-ctl` installed.
  - `clinfo` is **not** installed.
  - The system library `libturbojpeg` is **not** installed (see Q3).
- **`~/physical-ai-hackathon` exists** as described in spec 3.2.

| Environment | Python | Key packages |
|---|---|---|
| Studio backend `.venv` | **3.13** | physicalai 0.4.1.dev26+ge089a02, physicalai-so101-plugin 0.3.0, physicalai-mujoco-plugin 0.5.0, physicalai-studio-plugin 0.5.0, physicalai-train 0.3.0 (editable), lerobot 0.7.0, openvino 2026.4.1, torch 2.15.0+cu132, mujoco 3.17.0, rustypot 1.13.1, feetech-servo-sdk 1.0.0, iceoryx2 0.9.0, jsonargparse 4.52.0 |
| `envs/sim` | 3.12 | physicalai 0.4.0, physicalai-mujoco-plugin 0.5.0, mujoco 3.17.0, mjviser 0.0.14, openvino 2026.4.1 |
| `envs/vision` | 3.12 | anomalib **2.7.1**, nncf 3.4.0, torch 2.15.0, openvino 2026.4.1, jsonargparse 4.46.0 |

Other facts:
- The `physicalai` repo checkout is at tag `physicalai-mujoco-plugin-v0.5.0` (c97f859). Studio is on `main` @ e4362bb (2026-11-23).
- The SO-101 MuJoCo model is at `~/.cache/mujoco_menagerie/models/robotstudio_so101-8b739c94709abfe1/so101.xml`.
- Cached timm backbones are `wide_resnet50_2.racm_in1k` and `resnet18.a1_in1k`, both in `~/.cache/huggingface/hub`.

**The reference team's environment (REF, for comparison):**
- `.python-version` is `3.13`, and `pyproject.toml` has `requires-python = ">=3.13"`.
- Their lock pins physicalai 0.4.1.dev5, so101-plugin 0.3.0, openvino 2026.4.1 and **anomalib 2.7.0**.
- They keep Anomalib and the robot in separate environments because of the jsonargparse conflict.

## Q1. Which `physicalai` version and plugins are installed, and do the names in spec 4.3 exist?

The versions are listed above. Every lead in spec 4.3 exists:

| Lead | Evidence |
|---|---|
| `physicalai.config.Config.load(source)` | `SP/physicalai/config/base.py:289` |
| `Config.instantiate(*, expected_type=...)` | `base.py:217` |
| `physicalai.runtime.RobotRuntime(robot, action_source, fps, cameras=None, callbacks=(), interpolator=None)` | `SP/physicalai/runtime/core.py:152-160` |
| `RobotRuntime.from_config(path)` | `core.py:310` |
| `RobotRuntime.run(*, duration_s=None, stop_event=None, return_to_initial_state=False) -> int` | `core.py:360-366`. `stop_event` is anything with `is_set()`. `runtime.stop()` (`core.py:345`) is thread-safe |
| `runtime.action_source.set_task(task)` | `PolicySource.set_task`, `SP/physicalai/runtime/action_sources/policy.py:61` |
| `runtime.robot.get_observation().joint_positions` | `SP/physicalai/robot/interface.py:40,95` |
| `runtime.robot.send_action(action, *, goal_time=0.1)` | `interface.py:109`. **The SO101 driver ignores `goal_time`** (`SP/physicalai_so101_plugin/so101.py:534` `_ = goal_time`), so it moves at servo speed |
| `physicalai.robot.connect(robot)` | A context manager (`SP/physicalai/robot/connect.py:20-43`) |
| Plugins | `physicalai.robot.SO101` lazily forwards to `physicalai_so101_plugin.SO101` (`SP/physicalai/robot/__init__.py:62-66`). `physicalai.robot.SharedRobot` → `physicalai.robot.transport` |

Additional runtime hooks:
- **Callbacks.** These are duck-typed and need no inheritance (`SP/physicalai/runtime/_callback_bus.py`): `on_tick(TickEvent)`, `on_lifecycle`, `on_metrics`, `on_inference`.
- **`on_action_ready(action, step) -> action`** can transform the action. Its exceptions **end the run** (`core.py:111-123`). That makes it the right hook for our safety clamp.
- **Shutdown.** `RobotRuntime` stops on a stop request, `duration_s`, Ctrl+C, or an error.
- **Built-in return-home behaviour.** `return_to_initial_state` aborts on a tracking error above 15% of travel and then holds the measured pose (`core.py:749-798`).

**Python version constraint (contradicts spec 2.7 and 3.1):**
- `physicalai` core is `Requires-Python >=3.11`, but `physicalai-so101-plugin` and `physicalai-mujoco-plugin` are `>=3.12` (their `dist-info/METADATA`).
- `uv pip compile --python-version 3.11` of `physicalai-so101-plugin` fails: "all versions of physicalai-so101-plugin only support >=3.12".
- `physicalai-studio` itself requires `>=3.13,<3.14`.
- So **the real SO-101 driver cannot be installed in a Python 3.11 env.** Either the event's `intel_dev_env` is not 3.11, or it has no SO-101 plugin.
- This is recorded in `DECISIONS.md` and must be checked on site (see `ONSITE_TODO.md`).

## Q2. What does a robot observation contain, in which units, and can extra servo registers be read through the same connection?

**Real SO-101:**
- **Observation type.** `SO101Observation(joint_positions: (6,) float32, timestamp=time.monotonic(), sensor_data=None, images=None)` (`so101.py:79-97`). `sensor_data` is always `None`; the docstring says "no extra sensors available on SO-101".
- **Joint order.** `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` (`SP/physicalai_so101_plugin/constants.py:SO101_JOINT_ORDER`).
- **Units.** The default is `unit="normalized"` and calibration is **required**; `ValueError` otherwise (`so101.py:135,162-168`).
  - Body joints map their calibrated tick range linearly onto [-100, 100]. The gripper maps onto [0, 100] (`_conversion.py:ticks_to_normalized`).
  - `unit="degrees"` is also available. Degrees are measured from the **calibrated range midpoint** with 360/4095 per tick (`_conversion.py:ticks_to_degrees`).
  - Raw ticks are only available through `SO101.uncalibrated()`.
- **Calibration** is the LeRobot JSON format: `{joint: {id, drive_mode, homing_offset, range_min, range_max}}` (`calibration.py:from_dict`).
- **Commands are clamped.** Normalized commands are clipped to [-100, 100] or [0, 100] and to the calibrated tick range (`so101.py:566-583`). That is a built-in range clamp; we still add our own per-tick step limit.
- **What `connect()` writes to the servos.**
  - P=16, I=0, D=32, and acceleration 254.
  - On the gripper: max torque 500, protection current 250, overload torque 25.
  - Then torque is enabled for a follower (`so101.py:593-623`).
- **What `disconnect()` does.** A follower holds its current position with torque on (`so101.py:457-485`, `_hold_position`).
- **Extra registers (load 60, temperature 63, current 69).**
  - The driver does not read them; it only sync-reads `PRESENT_POSITION` (56).
  - They **can** be read through the same connection, because the driver keeps a private `_connection` holding `port_handler` and `packet_handler` (`so101.py:69-76,407-412`). The SDK provides `packet_handler.read1ByteTxRx(port, id, addr)` and `read2ByteTxRx(...)` (`SP/scservo_sdk/protocol_packet_handler.py:311,324`).
  - This only works when our process owns the `SO101` object directly. It also has to happen in the same thread as the control loop, because the bus is half-duplex.
  - **With `SharedRobot`** (Studio's exported `runtime.yaml` wraps the driver in it, see Q5), the driver lives in an owner subprocess, so the bus is unreachable from our process.
  - Decision: `RealArm` constructs `SO101` directly. Telemetry is read at 5 to 10 Hz between control ticks, through `_connection`, which is a private API. If that attribute disappears, telemetry falls back to positions only.

**Simulator (`SharedRobot` attached to `physicalai-mujoco`), measured:**
- The observation type is `TransportObservation`, with joint names as above and the same normalized units (`SP/physicalai_mujoco_plugin/profiles/so101.py:113` `default_unit="normalized"`).
- `sensor_data={'velocities': (6,)}` and `images=None`.
- At rest it read `pos=[0, 0.03, 0.03, 0.01, -1.74, 9.09]`.

## Q3. How can our code get a frame from a camera the policy runtime already holds, and how does `SharedCamera` behave here?

Source facts:
- `RobotRuntime` reads each camera **once per cycle** with `camera.read_latest()` and passes the frames to `on_tick(TickEvent)` as `event.camera_frames` (`core.py:467,489-502`, `events.py:TickEvent`).
- So, **inside the robot loop process**, a runtime callback can take the frame the policy just used, with no second device open. This is our primary path: frame source `runtime:<camera>`. Frames are HWC uint8 RGB (`SP/physicalai/capture/frame.py`).
- Outside the runtime loop (for example during a scripted move), we can call `runtime.cameras[name].read_latest()` on the same object.

`SharedCamera` facts:
- It is an iceoryx2 subscriber. A publisher subprocess owns the device (`SP/physicalai/capture/transport/_shared_camera.py:1-14`).
- `SharedCamera.from_config(cfg, *, service_name=None, color_mode=RGB, zero_copy=False, validate_on_connect=False, overwrite_settings=False, idle_timeout=5.0)` spawns or attaches.
- `SharedCamera.from_publisher(service_name)` attaches only.
- The service name is derived from the inner recipe, for example `physicalai/camera/UVCCamera/video0/frame`.

Test on the laptop webcam (`scratchpad/q3/q3_shared_camera.py`, run in the Studio venv):

| Step | Result |
|---|---|
| Default `UVCCamera(backend="v4l2")` uses `pixel_format="mjpeg"` | The **publisher failed**: `RuntimeError: Unable to locate turbojpeg library automatically` (system `libturbojpeg` is missing; installing it needs `sudo apt install libturbojpeg`). This is a plausible cause of the reference team's "SharedCamera failed to start" |
| With `backend_options={"pixel_format": "yuyv"}` | Subscriber A connected in 0.79 s. Frame `(480, 640, 3) uint8` |
| Second subscriber B, `SharedCamera.from_publisher(service)` | Connected and received frames (seq 4) |
| Read rate | 15.5 fps with `read()` (the webcam's auto exposure lowers the frame rate) |
| Direct `UVCCamera` open of `/dev/video0` while shared | **Failed: `[Errno 16] Device or resource busy`**. A device can never be opened twice |
| Shutdown | The publisher logged "No subscribers for 3.0s, shutting down" and exited by itself |

Conclusions:
- In the robot loop, take frames from the runtime. Any other process (preview tool, dashboard) must never open a camera the robot loop uses; it gets JPEG frames from our ZeroMQ publisher.
- On site, check `libturbojpeg` before using MJPEG at 1280×720. YUYV on the D415 and the webcam may limit resolution and frame rate.

## Q4. How does Studio connect to the MuJoCo simulated SO-101, and can the same robot interface drive it from our code?

**How the sim is started:**
- `physicalai-mujoco start` builds a `MuJoCoRobot` and publishes it through `SharedRobot.from_config(..., name=owner_name)` (`SP/physicalai_mujoco_plugin/__main__.py:565-630`).
- The default name is `mujoco-so101-follow` (`constants.py:42`).
- The transport is **Zenoh** (peer mode, loopback TCP endpoint derived from the name), not iceoryx2 (`SP/physicalai/robot/transport/_shared_robot.py:4`, `_session.py:31-61`).

**How Studio attaches:** with `SharedRobot.attach(name=..., allow_remote=..., connect_timeout=...)` (`SP/physicalai_mujoco_plugin/studio_catalog.py:767-771`).

**Executed test:**
- Started the sim:
  ```
  physicalai-mujoco start --profile so101 --scene single_pick_place --no-gui --http-port 18080 --name q4-so101
  ```
- Ran `SharedRobot.attach("q4-so101").connect()`: attached in 0.02 s, `joint_names` correct.
- Sent `send_action(pos + [20,0,0,0,0,0])` for 2 s: `shoulder_pan` went from 0.00 to 20.0, so the arm moved.
- `GET /cameras` listed `wrist` and `overview` (640×480@30). `/cameras/overview/frame.jpg` returned a 21.7 kB JPEG.

**Answer: yes.** Our code can drive the simulated SO-101 through the same `Robot` protocol (`SharedRobot`) and the same normalized units as the real driver. `SimArm` is feasible.

**Scenes:**
- `single_pick_place`: one block and a target disc. This is the SO-101 default.
- `yahtzee`: 6 dice and a cup.
- `conveyor_sort`: belt items plus 4 bins.
- `bucket_sort` and `floor_flat` are not available for SO-101.
- Source: `SP/physicalai_mujoco_plugin/scene_registry.py:631-777`.

**Sim cameras:**
- The robot camera is `wrist`; the scene camera is `overview`.
- Fetch frames over HTTP at `/cameras/<name>/frame.jpg` or `/mjpeg`. `SharedRobot` observations carry no images.

**The sim and Python 3.11:** the sim runs in the Studio venv (3.13) or `envs/sim` (3.12). Our 3.11 runtime env attaches to it with `physicalai[transport]` (core, `>=3.11`), which resolved for 3.11 as `physicalai==0.4.0` and `eclipse-zenoh==1.9.0`.

## Q5. What does a Studio export of an ACT policy contain, and how is its device chosen?

Facts from source (a subagent read these; I spot-checked the key lines):
- **Where the exports come from.** Training writes `<models>/<model_id>/{model.ckpt, exports/<backend>/...}` (`BE/training/job.py:48,68,440,660`).
- **ACT's OpenVINO export** writes `act.xml`, `act.bin` and `manifest.json` (`LIB/export/mixin_policy.py:452-567`). ACT exports with `compress_to_fp16=False` (`LIB/policies/act/policy.py:784`).
- **Normalization stats are inside the graph** (`LIB/policies/act/model.py:177-181`).
- **Stale docs.** `library/docs/how-to/export/export_inference.md` lists `model.xml` and `metadata.yaml`, which the code does not write.
- **The download zip.**
  - The endpoint is `GET /api/models/{id}/exports/{backend}/download?environment_id=&device=&task=` (`BE/api/models.py:185-226`).
  - With an environment, the zip adds `runtime.yaml` and `README.md` (`BE/services/model_download_service.py:89-95`).
  - `runtime.yaml` (`BE/services/runtime_export.py:51-104,181-194`) contains:
    - `class_path: physicalai.runtime.RobotRuntime`
    - `robot`: `physicalai.robot.SharedRobot` wrapping `physicalai_so101_plugin.SO101` (port, calibration, `unit: normalized`)
    - `cameras`: `physicalai.capture.SharedCamera` wrapping `physicalai.capture.UVCCamera`
    - `fps: 30.0`
    - `action_source`: `physicalai.runtime.PolicySource` with `model: physicalai.inference.InferenceModel{export_dir: ./exports/openvino, backend, device}`, `execution: SyncExecution|AsyncExecution`, and `action_queue: ChunkedActionQueue(LerpSmoother)`
  - The reference team's `REF/config/pi05-ricotta-runtime.yaml` has the same shape.
- **How the device is chosen.**
  - It is the `device` field of `InferenceModel`.
  - **`device="auto"` resolves to `CPU` for OpenVINO**, not GPU (`SP/physicalai/inference/model.py:159-161,681-682`; `adapters/openvino.py:165-171`).
  - Studio's download fixes `device` to whatever was chosen at download time, so we must set it explicitly (`GPU` for the iGPU) by editing `runtime.yaml`.
  - Extra `**adapter_kwargs` reach `core.compile_model(config=...)` (`model.py:170` → `adapters/openvino.py:106-110`). So `CACHE_DIR` can probably be passed. This is inferred from the code and will be verified in M8 or on site.
- **Calling the model.**
  - Load with `InferenceModel(export_dir, backend="openvino", device="GPU")`.
  - Inputs are `state` (1×6 float32) and `images` (single camera) or `images.<cam>` (several), as HWC uint8 with a batch axis (`constants.py:10-15`, `policy.py:643-710`).
  - `predict_action_chunk(obs)` returns `(chunk_size, 6)`, with ACT's chunk size defaulting to 100. `select_action(obs)` returns `(6,)` (`model.py:327-373`).

## Q6. What is the supported way to train on a subset of episodes?

- **The library supports it.** `LeRobotDataModule(..., episodes: list[int] | None = None)` (`LIB/data/lerobot/datamodule.py:130,313-360`). This passes through to LeRobot 0.7.0 `LeRobotDataset(..., episodes=[...])` (`SP/lerobot/datasets/lerobot_dataset.py:53-58`).
- **Caveat:** normalization stats may be computed over all episodes (`datamodule.py:365-379`). This was not fully traced.
- **Studio's UI and API do not support it.**
  - `TrainJobPayloadBase` has no episodes field and uses `extra="forbid"` (`BE/schemas/job.py:91-240`).
  - The training worker copies the whole dataset (`BE/workers/training_worker.py:84-89`).
  - It builds `LeRobotDataModule` without `episodes` (`BE/training/job.py:391-400`).
- **Supported path, the CLI:**
  ```
  physicalai fit --config act.yaml
  ```
  with `data.init_args.episodes: [0..24]` and `root: <dataset dir>` (`LIB/cli/_dispatch.py:26-63`).
- **Smoke run:** `--trainer.max_steps 50`. Note that `fast_dev_run` writes no checkpoint.
- **Export:**
  ```
  physicalai export --policy physicalai.policies.ACT --ckpt_path X.ckpt --backend openvino --output_dir exports/openvino
  ```
  (`LIB/cli/export.py:29-54,80`).
- **Where this runs.** All of this needs the Studio or training environment (Python ≥3.12 because of physicalai-train), not our 3.11 runtime env. The full procedure goes in `docs/POLICY_PIPELINE.md`.

## Q7. Anomalib 2.6.0: export call, output names, INT8 export options

Anomalib 2.6.0 is not installed anywhere; `envs/vision` has 2.7.1. I downloaded the 2.6.0 wheel into the scratchpad with `--no-deps` and read its source.
- **Requirements.** `Requires-Python >=3.10` and `jsonargparse[signatures]<4.47.0,>=4.27.7`. The `openvino` extra pulls `nncf>=2.10.0`, `onnx>=1.16.0`, `onnxscript` and `openvino>=2024.0`.
- **Export.**
  - `Engine.export(model, export_type, export_root=None, input_size=None, compression_type=None, datamodule=None, metric=None, ov_kwargs=None, onnx_kwargs=None, ckpt_path=None)` (`anomalib/engine/engine.py:754-768`).
  - Underneath it calls `model.to_openvino(export_root, input_size=(h, w), compression_type=..., datamodule=..., metric=..., ov_kwargs=..., onnx_kwargs=...)` (`anomalib/models/components/base/export_mixin/mixin.py:229-240`).
- **Output names.** They are the non-`None` fields of `InferenceBatch` (`mixin.py:188`): `pred_score`, `pred_label`, `anomaly_map`, `pred_mask` (`anomalib/data/dataclasses/torch/base.py:26-38`).
  - With the default post-processor, `pred_score` and `anomaly_map` are min-max normalized around the training threshold, so the threshold maps to **0.5**.
  - `pred_label` and `pred_mask` are thresholded (`anomalib/post_processing/post_processor.py:197-237`).
  - Pre-processing (resize and normalize) is baked into the exported graph. The seed inspector feeds RGB float in [0, 1], NCHW.
- **INT8 options.** `CompressionType` (`anomalib/deploy/export.py:53`):
  - `FP16`
  - `INT8`: weight-only
  - `INT8_PTQ`: full PTQ, needs `datamodule`
  - `INT8_ACQ`: accuracy-controlled, needs `datamodule` and `metric`
- **PatchCore defaults** (`anomalib/models/image/patchcore/lightning_model.py:141-153`): `backbone="wide_resnet50_2"`, `layers=("layer2","layer3")`, `coreset_sampling_ratio=0.1`, `num_neighbors=9`.
- **Resolution for 3.11.** `uv pip compile --python-version 3.11` of `anomalib[openvino]==2.6.0` with CPU torch resolves to `anomalib==2.6.0, torch==2.15.0+cpu, torchvision==0.29.2+cpu, openvino==2026.5.0, nncf==3.5.0, jsonargparse==4.46.0, lightning==2.6.6, timm==1.0.31`.
- **NNCF fallback.** Spec 7.3.6 asks for NNCF PTQ on real crops. We can use `CompressionType.INT8_PTQ` with our datamodule, or call `nncf.quantize` on the FP IR with a calibration dataset. Decided in M3.

## Q8. Which OpenVINO version resolves for Python 3.11, and which devices does this laptop expose?

- **Resolution.** `uv pip compile --python-version 3.11` resolves `openvino==2026.5.0` as the newest. `2026.4.1` is what the Studio venv and the reference team use. Spec 3.1 expects 2026.3 at the event.
- **Devices.** `ov.Core().available_devices` in the Studio venv returns `['CPU', 'GPU']`:
  - `CPU` = AMD Ryzen 5 5600H
  - `GPU` = **NVIDIA GeForce RTX 3050 Laptop GPU (dGPU)**, through OpenCL
  - There is no Intel GPU and no NPU.
- **Consequence:** "the Intel GPU" in the M3 acceptance criteria cannot be tested here. OpenVINO `GPU` on this machine is the NVIDIA card, and benchmarks here are labelled with the real device name.

## Q9. Is RAPL readable without root?

**No.**
- `/sys/class/powercap/intel-rapl:0/energy_uj` and `intel-rapl:0:0/energy_uj` have mode `-r-------- root root`.
- `cat` gives `Permission denied`.
- Zones present: `package-0` and `core` (the AMD RAPL interface).

The benchmark records energy as "not measured" unless the file is readable. Making it readable needs `sudo chmod` or a udev rule, which counts as a system change, so ask first.

## Q10. Which Python does the installed `physicalai` require, and can the robot extra run on 3.11? (spec v2)

- **`physicalai` 0.4.1.dev26 core:** `Requires-Python: >=3.11` (`SP/physicalai-0.4.1.dev26+ge089a02.dist-info/METADATA`). Its own extras are gated: `plugin-so101` requires `python_version >= '3.12' and < '3.14'`; `plugin-mujoco` requires `>= '3.12'`.
- **`physicalai-so101-plugin` 0.3.0:** `Requires-Python: >=3.12`. Running `uv pip compile --python-version 3.11` on it fails with "all versions of physicalai-so101-plugin only support >=3.12".
- **`physicalai-mujoco-plugin` 0.5.0:** `>=3.12`.
- **`physicalai-studio`:** `>=3.13,<3.14`. The reference team's robot package used `requires-python >=3.13`.
- **Answer:** the core (`SharedRobot`, `RobotRuntime`, `InferenceModel`, capture) installs on 3.11, and our `.venv` uses it to drive the sim. **The real SO-101 driver cannot run on 3.11.** So the `robot` extra gets its own env, `.venv-robot`, on Python 3.12 (see `DECISIONS.md` #42). Our own code stays 3.11-compatible.

## Q11. Studio REST API (spec v2)

- **Evidence:** the Studio backend was run from its own venv binary, with `STORAGE_DIR` pointed at a scratch folder so the real install stayed untouched (`STORAGE_DIR=<scratch>/storage physicalai-studio serve --host 127.0.0.1 --port 7860`). `GET /api/health` returned `{"status":"healthy"}`.
- **OpenAPI spec:** saved to `docs/studio_openapi.json` (title "Physical AI Studio", version 0.3.0).
- **Endpoints named in spec 4.3 all exist:**
  - `GET /api/jobs`, `POST /api/jobs:train`, `GET/DELETE /api/jobs/{job_id}`, `POST /api/jobs/{job_id}:interrupt`
  - `GET /api/projects/{id}/models`, `GET /api/models/{id}/exports/{backend}/download?environment_id&device&task`
  - `GET /api/dataset/{id}/episodes`: a list of `EpisodeInfo {episode_index, tasks, length, fps, videos}`
  - `GET /api/projects/{id}/tasks`
  - `GET /api/system/devices/training`: here `cpu` plus `cuda` (RTX 3050), with `remote_available: true`
- **The training payload** (`POST /api/jobs:train`) is `LocalTrainJobPayload | RemoteTrainJobPayload`.
  - Required: `project_id`, `dataset_id`, `policy`, `model_name`.
  - Optional: `max_epochs`, `max_steps`, `batch_size`, `val_split`, `device`, `precision`, `export_backends`, `augment_images`, LoRA fields, `snapshot_id`, `training_target` ("local" or "remote").
  - Remote training also needs `remote_trainer_id`. It starts paid GPU time.
- **Episode subsets: the payload has NO episodes field**, and there is no endpoint that creates a snapshot. So **each subset must be its own dataset.** The API allows this without touching the original:
  1. `GET /api/dataset/{id}/download` (zip).
  2. Re-import it as a new dataset: `POST /api/projects/{pid}/imports/datasets:prepare` (form: `dataset_name`, `format_hint`), then `PUT .../{job_id}:upload` (multipart `archive`), then `POST .../{job_id}:finalize` (`environment_id`, `default_task`).
  3. `DELETE /api/dataset/{new_id}/episodes` with body `[25, 26, ...]` on the copy. Studio's own code rewrites the dataset.
  - `secondlook studio subset` automates this. Episode order is preserved, so the first 25 and 50 are subsets of the first 100.

## Gripper units (spec v2 8.2)
- The SO-101 driver reports the gripper as normalized **0..100 over the calibrated tick range** (`_conversion.py:ticks_to_normalized`, gripper branch).
- In the MuJoCo sim the value **grows as the jaws open**: 0 is closed, and 60 opened the jaws around the 4 cm cube. Closed on the cube it read about 25; closed on nothing, 0.
- On the real arm the direction depends on the calibration's `drive_mode`. Confirm it with `ONSITE_TODO` #12.

## Q8 addendum: OpenVINO devices with full names (2026-12-02)

`ov.Core()` in `.venv`, `.venv-robot` and `.venv-train` (OpenVINO 2026.4.1), all identical:

| Device | FULL_DEVICE_NAME | Type | Capabilities |
|---|---|---|---|
| CPU | AMD Ryzen 5 5600H with Radeon Graphics | integrated | FP32, INT8, BIN, EXPORT_IMPORT |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (dGPU) | **discrete**, vendor 0x10de, arch v8.6.0, 3.7 GiB | FP32, INT8, BIN, EXPORT_IMPORT (no FP16 listed) |

- `lspci` also shows an AMD Radeon Vega iGPU (Cezanne). **OpenVINO does not expose it**: its GPU plugin targets Intel GPUs, and only the NVIDIA OpenCL ICD is installed.
- The spec's "NVIDIA GPU plus Intel iGPU" for this laptop is wrong. There is no Intel GPU here, and every "GPU" result on this laptop is the NVIDIA card through OpenCL.
- **Measured behaviour of that GPU:**
  - Dynamic input shapes fail to compile (`CL_BUILD_PROGRAM_FAILURE`); the static 1×3×256×256 reshape works.
  - FP16-compressed PatchCore fails to compile (`[GPU] Could not find a suitable kernel for convert:Transpose…` on the 1536×3072 memory-bank tensor).
  - FP32 and INT8 IRs compile and execute in float16 (`INFERENCE_PRECISION_HINT`). The CPU executes in float32.
