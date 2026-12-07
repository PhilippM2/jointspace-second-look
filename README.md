# Second Look

[![tests](https://github.com/PhilippM2/jointspace-second-look/actions/workflows/tests.yml/badge.svg)](https://github.com/PhilippM2/jointspace-second-look/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Team **Joint Space**, Intel Physical AI Challenge (Zürich, 4–6 Dec 2026).

A Duplo brick lies on a pick station. A side camera scores it for defects with Anomalib, and the verdict becomes the task of a learned ACT policy that puts the brick in the right bowl: **good → blue, defect → pink, unsure → green (review)**. The policy runs on the NPU, the inspection on the iGPU, all on one Intel Core Ultra laptop. A live dashboard shows every decision and its reason.

![Live dashboard](docs/dashboard_v5.png)

## My role

I (Philipp Markus, [@PhilippM2](https://github.com/PhilippM2)) led the team and built the system:

- **Spec and architecture:** wrote the build spec ([BUILD_SPEC.md](BUILD_SPEC.md)) and made the design decisions ([docs/DECISIONS.md](docs/DECISIONS.md)). The code was built spec-driven with an AI coding agent, milestone by milestone, each one gated by tests.
- **Defect detection:** data capture, Anomalib 2.7 PatchCore training, OpenVINO INT8 export and calibration on the iGPU ([docs/DETECTION_ITERATIONS.md](docs/DETECTION_ITERATIONS.md)).
- **Policy:** recorded the 76 teleoperation demos and trained the task-conditioned ACT policy in Intel Physical AI Studio; it turns the verdict into the target bowl, trained on the laptop's iGPU and deployed on the NPU ([docs/POLICY_SORT.md](docs/POLICY_SORT.md)).
- **Integration and benchmarks:** the closed loop on the real SO-101 cell, latency, power and thermal measurements per device, the live dashboard, the pitch deck ([docs/SecondLook_JointSpace.pdf](docs/SecondLook_JointSpace.pdf)).

Team Joint Space: Philipp Markus, Aryan Kumar Singh, Youness El Mourid, Saurabh Kumar.

- Youness El Mourid – SO-101 hardware assembly and wiring of the leader and follower arms for the Intel Physical AI Studio workflow. GitHub: https://github.com/Y00NSS

## Final event setup (Sunday 6 Dec)

```
PERCEIVE            DETECT                         REASON                              ACT                OPTIMIZE
side RealSense  ->  Anomalib 2.7 PatchCore     ->  verdict -> task index           ->  SO-101 follows ->  OpenVINO on
1920x1080 crop      score + heatmap, iGPU INT8     "put the brick in the pink bowl"    60-step chunks     NPU / iGPU / CPU
                    GOOD / DEFECT / REVIEW         ACT (top + wrist camera, joints)
```

| What | Measured on the event laptop (Core Ultra X9 388H) |
|---|---|
| Anomalib inspection (PatchCore, 289 good images, no defect samples) | 12 ms per image on the iGPU, INT8 |
| ACT policy, 60-step action chunk | NPU 2.0 ms, iGPU 1.8 ms, CPU 33.2 ms (OpenVINO, median of 200) |
| ACT training, 40k steps on 76 teleop demos | 2 h 47 min on the laptop's Arc iGPU (XPU), no cloud |
| Package power | idle 1.3 W; policy on the NPU at 30 Hz +0.8 W; Anomalib flat out 28 W = 0.14 J per image |
| Peak package temperature | 61 °C in a live run, 73 °C under full iGPU stress |
| Live runs, centred bricks | 5/5 placed in the bowl the verdict asked for; 3/3 defects caught, 0 escaped; cycle 17 s median (look + verdict 0.2 s) |

**Honest limits.** The policy learned from 76 demos with the brick in one spot: shifted 2–3 cm, it grasps where the brick usually lies and misses. More varied demos fix that. Borderline scores (0.5 ± 0.08) go to the review bowl instead of a guess. Details: [docs/POLICY_SORT.md](docs/POLICY_SORT.md).

Run it (event laptop):

```bash
# policy sort with the live dashboard (http://127.0.0.1:8050, press Start)
SECONDLOOK_PY=.venv-policy/bin/python scripts/start.sh --config config/cell_policy.yaml up --arm real --pick policy --views side --bricks 0 --max-looks 1
# same inspection, scripted pick and place
SECONDLOOK_PY=.venv-policy/bin/python scripts/start.sh --config config/cell.yaml up --arm real --pick scripted --views side --bricks 0 --max-looks 1
```

The sections below describe the full system, which also supports a second look (turn the brick and inspect again when unsure), the mock arm for development without hardware, and the evaluation and report tools.

## Quick start (any Linux laptop, no robot)

Needs `git`, [`uv`](https://docs.astral.sh/uv/) and internet for the first install. Python 3.11 is fetched by uv if missing.

```bash
git clone <this repo> second-look && cd second-look
unset PYTHONPATH                       # e.g. ROS adds incompatible packages to it
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -e ".[dev,sim]"
source .venv/bin/activate

pytest                                 # all tests pass; hardware/sim tests skip themselves
secondlook doctor                      # PASS/WARN/FAIL per line, with the fix for each failure
secondlook run --arm mock --bricks 300 # mock arm + mock inspector; prints MOCK DATA results
```

Expected end of the mock run (`config/cell.yaml` defaults, `mock.seed: 0`; measured at the commit that last
edited this section):

```
=== 300 bricks | 300 sorted | 0 aborted ===   [MOCK DATA]
...
accuracy 77%   defects caught 62/129   escaped defects 67   false rejects 1
```

Live dashboard with the mock arm (open http://127.0.0.1:8050/ and press Start, or Space/Esc to stop):

```bash
secondlook up --arm mock --bricks 0
secondlook replay              # in a second terminal after a run, with `secondlook dash` running
```

### Regression table (BUILD_SPEC 4.2), mock, seed 0, 300 bricks

Each row is one command; `tests/test_regression.py` asserts the same numbers. `--keep-going` lets the run go on
past a failed pick as the seed did (otherwise three failed picks stop the run for the operator, and the count
depends on where that happens). `legacy_max` is the seed's rule (max over all looks); `per_face_median` is ours.

| rule | views | max looks | faces required | defects caught | false rejects | command |
|---|---|---|---|---|---|---|
| legacy_max | side | 1 | 1 | 26/129 | 2 | `secondlook run --arm mock --bricks 300 --seed 0 --keep-going --rule legacy_max --views side --max-looks 1 --require-faces 1` |
| legacy_max | side | 3 | 2 | 45/129 | 13 | `... --rule legacy_max --views side --max-looks 3 --require-faces 2` |
| legacy_max | top, side | 3 | 3 | 67/129 | 11 | `... --rule legacy_max --views top,side --max-looks 3 --require-faces 3` |
| per_face_median | side | 1 | 1 | 26/129 | 2 | `... --rule per_face_median --views side --max-looks 1 --require-faces 1` |
| per_face_median | side | 3 | 2 | 42/129 | 1 | `... --rule per_face_median --views side --max-looks 3 --require-faces 2` |
| per_face_median | top, side | 3 | 3 | 64/129 | 16 | `... --rule per_face_median --views top,side --max-looks 3 --require-faces 3` |
| per_face_median (default) | top, side | 4 | 3 | 62/129 | 1 | `secondlook run --arm mock --bricks 300` (same result with `--seed 0 --keep-going`) |

The default run and the "top, side, 3 looks" row differ because the default allows 4 looks: the median over
more looks lets 2 subtle defects fall below the threshold, and cuts false rejects from 16 to 1.

## Commands

| Command | Purpose |
|---|---|
| `secondlook doctor [--arm real]` | Preflight: packages, OpenVINO devices, groups, serial ports, cameras, config, model compile and warm-up |
| `secondlook cameras list / preview / lock / roi` | Find cameras, show a live preview page, lock exposure/gain/WB/focus, pick the ROI |
| `secondlook capture --view side --split train --label good` | Burst capture into `data/<view>/<split>/<label>/` |
| `secondlook inspect all --view side` | Train (Anomalib 2.7.0), export, calibrate on val, test, INT8, benchmark |
| `secondlook waypoints record/list/goto/play` | Arm poses (stored with their calibration identity) |
| `secondlook run --arm mock\|sim\|real` | The sorting loop |
| `secondlook eval sort / eval policy --plan ...` | Scored trials following a trial plan |
| `secondlook report` | Charts, JSON and `summary.md` in `reports/` |
| `secondlook dash` / `secondlook up` / `secondlook replay` | Dashboard; dashboard plus robot loop; re-play a stored run |
| `secondlook stop` | Stop now from a terminal (offers a force-kill if the robot loop does not answer within 5 s) |
| `secondlook relax` | Move home slowly, then torque off (real arm only) |
| `secondlook home save / home go` | Save the current pose as home; return there with the reset procedure (hold, smooth move, abort on lag) |
| `secondlook studio datasets / models / jobs / subset / train / export / fix-cameras` | Physical AI Studio REST API: episodes per task, one dataset per 25/50/100 subset, training (typed confirmation; remote costs money), validated export download |

`config/cell.yaml` is the single file edited on site. A bad value fails with the key's path and what a valid value looks like.

## Environments

| Env | Python | For |
|---|---|---|
| `.venv` | 3.11 | Runtime: mock and sim robot loop, OpenVINO inference, dashboard, tools. Extras `dev`, `sim` (attach to the MuJoCo sim) |
| `.venv-robot` | 3.12 | The same code plus the real SO-101 driver (`physicalai-so101-plugin` needs Python ≥3.12; `docs/RECON.md` Q10). Use it for `--arm real` |
| `.venv-train` | 3.11 | Anomalib 2.7.0 + CPU torch + NNCF. Used only through `secondlook inspect train/export/quantize` |

Create the robot env:

```bash
uv venv -p 3.12 .venv-robot
uv pip install -p .venv-robot/bin/python -e ".[robot,sim,dev]"
SECONDLOOK_PY=.venv-robot/bin/python scripts/start.sh doctor --arm real
```

Create the training env (1.5 GB on disk, measured with `du` on the dev laptop):

```bash
uv venv -p 3.11 .venv-train
uv pip install -p .venv-train/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  "anomalib[openvino]==2.7.0" "torch==2.15.0+cpu" "torchvision==0.29.2+cpu" "openvino==2026.4.1" nncf pyyaml opencv-python-headless
uv pip install -p .venv-train/bin/python --no-deps -e .
```

On the event laptop use `scripts/install_event.sh`. It installs only what the existing env lacks, and refuses if that would change any installed package.

## Docs

- `docs/RUNBOOK.md`: Friday night, step by step, each step with its command and its pass condition
- `docs/ONSITE_TODO.md`: everything that could not be verified without the event hardware
- `docs/TROUBLESHOOTING.md`, `docs/ARCHITECTURE.md`, `docs/DATA_PLAN.md`, `docs/POLICY_PIPELINE.md`, `docs/SHOTLIST.md`
- `docs/STATUS.md` (resume file), `docs/DECISIONS.md`, `docs/RECON.md`

Mock data is always stored with `source = mock` and shown with a **MOCK DATA** label. No number from another team is ever shown as ours.
