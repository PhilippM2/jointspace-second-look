# Architecture

## Processes

```mermaid
flowchart LR
  subgraph RL["Robot loop: secondlook run (the ONLY owner of arm + cameras)"]
    SM["State machine<br/>core/state_machine.py"] --> ARM["RobotArm<br/>arm/robot_arm.py"]
    SM --> INS["Inspectors (OpenVINO)<br/>vision/ov_inspector.py"]
    ARM -->|"policy pick"| RT["physicalai RobotRuntime<br/>arm/policy.py"]
    INS -->|"runtime:&lt;cam&gt; frames"| RT
    SM --> BUS["EventBus<br/>core/events.py"]
    BUS --> W["SQLite writer thread<br/>logging/db.py"]
    BUS --> PUB["ZeroMQ PUB, small HWM, NOBLOCK<br/>core/transport.py"]
  end
  ARM <-->|"serial bus (one connection)"| SO101[(SO-101)]
  RT <--> CAMS[(cameras)]
  W --> DB[(runs/secondlook.db + runs/media)]
  PUB -->|"tcp://127.0.0.1:5556"| DASH["Dashboard: secondlook dash<br/>FastAPI + WebSocket"]
  DASH -->|"operator requests, REQ/REP tcp://127.0.0.1:5557"| CTL["Control thread<br/>core/control.py"]
  CTL -->|"flags + stop Event (checked every tick)"| SM
  DB --> DASH
  DASH --> BR[Browser]
```

- The robot loop never waits for a consumer. ZeroMQ drops messages for slow or absent subscribers, and the DB queue drops (and counts) instead of blocking.
- The dashboard is a separate process: it can die and restart without touching the arm (tested by SIGKILLing it mid-run).
- Operator controls are requests. The robot loop validates them against its state and executes them on its own thread. Stop sets an Event that every motion loop checks each control tick, and the arm then holds its measured pose.
- Only `--arm real` opens a serial port. Only the robot loop opens cameras the loop uses. Tools (`cameras preview`, `capture`) open cameras only when no loop runs.

## One brick

```mermaid
stateDiagram-v2
  [*] --> TopLook: brick on the table, arm home
  TopLook --> Pick
  Pick --> GraspCheck
  GraspCheck --> SideLook: grasp ok / unknown
  GraspCheck --> Regrasp: empty
  SideLook --> Decide
  Decide --> Rotate: ROTATE (unsure, or more faces required)
  Rotate --> GraspCheck
  Decide --> Regrasp: REGRASP (no brick in view)
  Regrasp --> Pick: at most max_regrasps
  Regrasp --> Aborted: too many
  Decide --> Place: GOOD / DEFECTIVE
  TopLook --> PickAndReject: studs clearly defective
  PickAndReject --> Place
  Place --> Home
  Home --> [*]
  Aborted --> [*]
```

The decision rules (`core/decision.py`, pure and unit-tested) are, in order:
1. No brick in view: REGRASP.
2. Any look at or above threshold + margin: DEFECTIVE.
3. Unsure with looks left: ROTATE.
4. Unsure with no looks left: DEFECTIVE.
5. Fewer clean faces than `require_faces`: ROTATE.
6. Otherwise GOOD.

## Scores
Each view's model is calibrated on its own val split: threshold `t`, margin `m` on a normalised scale. Its raw score is mapped onto the global decision scale, `s = T + (raw − t)·M/m`, clipped to [0, 1]. One pure decision function therefore serves views with different models.

## Environments

```
.venv (3.11)        runtime: numpy, opencv, openvino 2026.4.1, zmq, fastapi, mujoco 3.17 [+ physicalai sim/robot]
.venv-train (3.11)  anomalib 2.6.0, torch cpu, nncf  -> called as a subprocess for train / export / quantize
Studio / sim        physicalai-mujoco start ... (owner process); we attach through SharedRobot (Zenoh)
```

## Safety layers on every command
1. Min-jerk plan under the per-joint speed limits.
2. `SafetyFilter`: clamp to the calibrated range minus a margin, plus a per-tick step limit. It is also applied to policy actions through `on_action_ready`.
3. `Watchdog`: sustained tracking error and per-stage timeout, leading to `ArmAbort`.
4. On any exception or Ctrl+C: hold the measured pose. Torque off only via `relax`, after a slow move home.
5. The first run of each new motion on the real arm goes at 30% speed, after a y/N prompt.

## Data layout
```
config/cell.yaml            station config (validated)        config/waypoints.yaml   poses + calibration id
data/<view>/<split>/<label> captured frames + manifest.jsonl   models/<view>/          model.xml, model_int8.xml, metadata.json
runs/secondlook.db          runs, bricks, looks, stage_timings, telemetry, benchmarks, policy_trials, events
runs/media/<run>/           crop and heatmap JPEG per look      reports/                charts, JSON, summary.md
```
