# Second Look

Team **Joint Space**, Intel Physical AI Challenge (Zürich, 4–6 Dec 2026).

An SO-101 arm picks a Duplo brick. Cameras score it for defects. When the system is unsure, the arm rolls the brick 180° and looks again before dropping it in the good or the defect bowl. A live dashboard shows every decision and its reason.

The top and side views together see **3 of the brick's 6 faces** (studs, front, back). The two faces under the gripper jaws and the bottom are never visible. The docs and the dashboard state this openly.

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
| `secondlook inspect all --view side` | Train (Anomalib 2.6.0), export, calibrate on val, test, INT8, benchmark |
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
| `.venv-train` | 3.11 | Anomalib 2.6.0 + CPU torch + NNCF. Used only through `secondlook inspect train/export/quantize` |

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
  "anomalib[openvino]==2.6.0" "torch==2.15.0+cpu" "torchvision==0.29.2+cpu" "openvino==2026.4.1" nncf pyyaml opencv-python-headless
uv pip install -p .venv-train/bin/python --no-deps -e .
```

On the event laptop use `scripts/install_event.sh`. It installs only what the existing env lacks, and refuses if that would change any installed package.

## Docs

- `docs/RUNBOOK.md`: Friday night, step by step, each step with its command and its pass condition
- `docs/ONSITE_TODO.md`: everything that could not be verified without the event hardware
- `docs/TROUBLESHOOTING.md`, `docs/ARCHITECTURE.md`, `docs/DATA_PLAN.md`, `docs/POLICY_PIPELINE.md`, `docs/SHOTLIST.md`
- `docs/STATUS.md` (resume file), `docs/DECISIONS.md`, `docs/RECON.md`

Mock data is always stored with `source = mock` and shown with a **MOCK DATA** label. No number from another team is ever shown as ours.
