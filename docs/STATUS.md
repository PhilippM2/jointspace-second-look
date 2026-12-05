# Status

Resume file. Read `BUILD_SPEC.md`, then this file, then `docs/DECISIONS.md`. Dev env: `source .venv/bin/activate` (Python 3.11; `unset PYTHONPATH` if ROS is sourced).

## Pre-event checks 2026-12-04 (DECISIONS #73)
Control rate 30 Hz by default (was 50; the policy export's fps replaces it when loaded, shown in the top bar); shipped cell.yaml at ladder L0, shown level capped at highest passed + 1; "UNKNOWN" state fixed (loop announces its first state, server polls `status`); processor bars split into ours and other programs; REVIEW in the sim for tilted/occluded comes from the sim side model, not the scenario (no change); twin model has no meshes (no change). Tests needing L2 use `tests/cell_l2.py`. Full suite 319 passed, 9 skipped, 1 xfailed; headless check 54/54.

## Night queue 2026-12-04/05: summary (read this first)

**Check first in the morning**
1. Open the website once by hand: `.venv/bin/python -m secondlook up --arm mock` (or `run --arm mock` + `dash`), then `http://127.0.0.1:8050/`. Click through the nine pages; press Space and Esc (both must stop). Old page: `/classic`. Screenshots of every page in all states are in `web/check-out/` (regenerate with `.venv/bin/python scripts/webcheck.py`).
2. Command box with Claude was **not tried against the live API** (no key overnight). Export `ANTHROPIC_API_KEY` in the shell only, then type an unmatched sentence (ONSITE #51). `.venv` got `anthropic` 2.17.0 through `uv pip` (the venv has no pip); the robot env needs `pip install -e .[assist]`.
3. `secondlook dataset check` now also saves `runs/dataset_check.json` by default (DECISIONS #72). That is the one behaviour change outside the website in job C.
4. Job B: foreign_item, tilted and occluded now end in REVIEW in the live sim (3 bins); confirm that is what you want for the demo.
5. Not built: L5 of the ladder (needs detect-and-pick #37 and shadow twin #38, both skipped since job 2).

**Job 2** (deck, pack, 1f, policy cache, RUNBOOK dry run): done, last commit ad51941. Suite then: 235 passed, 9 skipped, 1 xpassed. Not built: 1g detect-and-pick, 8 shadow twin (ONSITE #37, #38).

**Job A** (review fixes): done, last commit 17bb2c9; suite 265 passed, 9 skipped, 1 xpassed. All five findings true and fixed (cell.yaml/frames.py, factory.py, bundle .venv-train, README rule numbers, deterministic load test).

**Job B** (bins, loop timing, ladder, commands, milestones): done, commits d923a16, 6156ed9, b08d284, 4b9c285, 1f3ef4f, plus 328a239 (sim scenarios accept REVIEW). All 8 live sim scenarios pass. Skipped: L5 apply (see above).

**Job C** (website, React + TypeScript + Vite in `web/`, build committed in `src/secondlook/dash/web_dist/`, nothing loaded from the internet):
- Shell (ba036f8): top bar (cell, state + level, REAL/SIM/MOCK/REPLAY, command box with Ctrl K and mic, CPU/iGPU/NPU busy, LIVE + loop rate, Stop); Space/Esc stop on every page; served at `/` and the page paths, classic at `/classic`.
- Command Center (5fdfa84): live verdict, looks, KPIs, ladder strip, devices, controls through the existing control channel.
- Inspector (10afd06): per-brick looks, face tiles, scores on the threshold axis, reason, decision path.
- Decision Flow (1d25696): flow from looks to bins with live counts, rule and brick table.
- Processors (3cc3d13, 1ad0a30): busy share per device, placement advice from benchmarks, stage timeline, loadbench table.
- History (4c4f5cb): milestones and one chart per measure with start, latest and change.
- Alerts (acc9248): grouped by severity with time, subject, cause, effect, fix, source, state; scene check, loop stops, ladder passes, model warnings; acknowledge kept in the browser only.
- Digital Twin (be1eca2): 3D arm from the twin feed (≤15 fps, only on new joint data, no shadows, paused when hidden; three.js only on this page), 3D/2D switch, per-motor table (gravity load labelled estimated), effort over the cycle. Shadow twin card says not built (#38).
- Analytics (3469341): accuracy by run with Wilson interval, truth against bin, score distribution with threshold and band, defects caught by face, pick success by scenario, time per stage; "not measured" without ground truth.
- Training (62aed35): datasets with the dataset check result, dropped episodes with reasons, training ledger, pick success against demos, inspection model per view.
- Command box: fixed commands locally (works offline); unmatched text to `claude-opus-5-5` only with `ANTHROPIC_API_KEY` in the server environment (never written anywhere, never sent to the browser; tested). The model's answer passes the same validation as a button; stop is never routed through it; "why was brick N rejected" is answered read-only from the stored reason and looks.
- Tests: front-end build passes (`npm run build`, tsc strict). Headless check (`scripts/webcheck.py`): 9 pages x idle/running/replay x 1920x1080 and 1366x768, `failed_states: 0` (no overlap, no clipped text, no script errors, no page scroll). `tests/test_website.py`: 24 passed. Full suite: 314 passed, 9 skipped, 1 xfailed (8 min 41 s).
- Loadbench (fake arm, 15 s per case, dev laptop), control period median / p99 / max: website closed 20.00 / 20.67 / 22.86 ms; open on Command Center 20.00 / 20.63 / 21.67 ms (p99 −0.04 ms vs closed); closed 19.99 / 20.67 / 21.34 vs open on Twin 20.00 / 21.04 / 22.39 ms (p99 +0.37 ms, max +1.05 ms). Policy latency not measured (no policy export here). Stored in `runs/secondlook.db` (loop_timing, loadbench).
- Not built / limits: shadow twin trace (#38); the arm in 3D is drawn as links and joints from the twin feed, not a mesh; Claude path and mic not tried live (ONSITE #51); real effort colours not seen (mock/sim have none, ONSITE #52). New ONSITE items #50 to #53, RUNBOOK section 4e, DECISIONS #71 and #72.

## Done
- **M0 recon.** `docs/RECON.md` answers Q1 to Q9 with evidence.
- **M1 core.**
  - Package `secondlook` (src layout) and `.venv` (Python 3.11, extras `dev,sim`).
  - `config/cell.yaml` with a typed validator whose error messages name the bad key.
  - Seed code moved in: decision → `core/decision.py`, bus tool → `arm/so101_bus.py`, physics → `twin/so101_physics.py`, viz → `dash/static/`, design and the seed sorter → `docs/design/`, setup scripts → `scripts/dev_setup/`.
  - State machine with top and side views, grasp check, regrasp and abort, and a one-look comparison verdict.
  - EventBus, a ZeroMQ publisher that never blocks, and a SQLite writer thread.
  - `secondlook run --arm mock` and `secondlook doctor`.
  - Tests: 35 pass, including the spec 4.2 regression table.

- **M2 cameras.**
  - Frame sources: V4L2, runtime camera, HTTP snapshot, folder.
  - `cameras list`, `cameras lock` (verified by read-back, stored in `cell.yaml`, re-applied on open), `cameras preview` and `cameras roi` (web page plus a numeric fallback).
  - `capture`, with per-session manifests and a split-leak guard.
  - Webcam data: `data/side/{train,val,test}/good` with 30 images each. It shows the room, because no object was placed.

- **M3 inspection.**
  - `.venv-train` with Anomalib 2.6.0, CPU torch and NNCF 3.5.
  - `secondlook inspect all --view side`: train, export, calibrate on val, test, NNCF INT8, benchmark on CPU and GPU. It writes `models/side/metadata.json` and benchmark rows in `runs/secondlook.db`.
  - `run --inspect model` scores live webcam frames, saving crops and heatmaps.
  - Dev data uses SYNTHETIC defects (labelled).

- **M4 arm.**
  - Motion: min-jerk with speed limits. Safety: clamp, step limit, watchdog, hold on abort, first-run slow plus confirm.
  - Waypoints with a calibration guard. A shared `RobotArm` for sim (SharedRobot) and real (SO101 direct), with register telemetry.
  - Policy pick through physicalai `RobotRuntime`, with the safety hooks. Grasp check, `relax`.
  - Full sorting cycles verified in the MuJoCo sim: `secondlook --config config/cell.sim.yaml run --arm sim`. The cube physically lands in the bowl.

- **M5 evaluation.**
  - `config/trial_plan.example.csv` (48 trials).
  - `eval sort` (truth from the plan) and `eval policy` (per checkpoint and demo count; the mock uses an invented, labelled model).
  - `report`: 10 charts, JSON, `summary.md` in `reports/`. Mock charts carry a MOCK DATA badge.

## Spec v2 (2026-12-02): finished milestones affected, fixed before continuing M6
- [x] **M0.** New Q10 (physicalai's Python requirement; robot extra on 3.11?) and Q11 (Studio REST API, `docs/studio_openapi.json`, episode subsets).
- [x] **M1.** Rule 7: the `robot` extra gets its own env with the newer Python (`.venv-robot`).
- [x] **M2.**
  - `cameras lock`: reference-image search (auto settles, then search exposure/WB/gain/focus to reproduce it, exposure cap, verified by image comparison).
  - Resolution check.
  - Empty images with the open gripper at inspect.
- [x] **M3.**
  - Sustained benchmark mode (≥100 s, throughput change, peak package temperature) and control-loop duty cycle.
  - The inspector refuses a resolution mismatch.
  - Presence uses the median empty image and the fraction of changed pixels.
- [x] **M4.**
  - `home save` / `home go` with the reset procedure; every run starts and ends with it.
  - Policy export validation (folder or zip, possibly wrapped in one top-level folder) before motion.
  - Presence polling only after the first policy tick.
  - `studio datasets/models/train/jobs/export` and `studio fix-cameras`.
  - Gripper units confirmed.
- M5: not affected.
- [x] M6: `docs/SHOTLIST.md` added.
- [x] M7: operator controls (Start, Finish after this brick, Stop now/Space/Esc, Reset to home, one policy instruction, alert sound with mute) over a localhost control channel; brick history thumbnails.

- **M6 launch and docs.**
  - `up` (doctor, then a dashboard process, then the robot loop).
  - `scripts/install_event.sh`: installs only missing packages, and refuses if pip would change an installed one (both paths tested).
  - `scripts/start.sh`.
  - README, RUNBOOK, TROUBLESHOOTING, ARCHITECTURE (mermaid), DATA_PLAN, POLICY_PIPELINE, SHOTLIST, ONSITE_TODO.
  - Fresh clone plus README only: 85 passed, 3 skipped; the mock run reproduces the table.

- **M7 dashboard and twin.**
  - `secondlook dash` / `up` / `replay` / `stop`.
  - The panels from the approved design, the twin from FK with the estimated gravity share, operator controls over a localhost control channel, an alarm with mute, and brick history with thumbnails.
  - Tests: control (stop <100 ms), dashboard API, node keyboard test, replay timing, dashboard SIGKILL mid-run (the loop finishes), twin mapping in the live sim.
  - Verified by eye in headless Chrome.
  - Restyled to `docs/design/dashboard_v5_reference.html` (DECISIONS 77–85): one 1920×1080 screen, five panels, re-look readings with medians; checked in headless Chrome for overlapping or clipped text; `docs/dashboard_v5.png`.

- **Follow-ups (2026-12-02).**
  - Per-face median decision rule with re-looks, plus wiggle-pose capture and check.
  - Offline install bundle, tested in a no-network Ubuntu 24.04 container.
  - OpenVINO device and precision corrections: the GPU here is NVIDIA; the old "FP16" model was FP32.
  - M8 policy smoke test in the sim: 4/5 presented through `RobotRuntime`, and the full robot loop with `--pick policy`.

## In progress
- Nothing. M9 and M10 were skipped, as asked.

## Next
- M7 dashboard and twin. `docs/ONSITE_TODO.md` collects the items that can't be verified here., M5 evaluation, M6 launch and docs, M7 dashboard and twin.

## Known issues
- The SO-101 plugin needs Python ≥3.12. The event env is expected to be 3.11 (`DECISIONS.md` #1).
- The dev laptop has no Intel GPU or NPU. OpenVINO `GPU` here is NVIDIA.
- RAPL is not readable without root.
- `libturbojpeg` is missing, so MJPEG capture through physicalai fails here (we use YUYV).
