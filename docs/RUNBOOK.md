# Runbook: Friday night (hacking starts 22:00)

Run every step in order. Each step has a command and a pass condition. If a step fails, look it up in `TROUBLESHOOTING.md` before moving on. Commands run from the repo root. `scripts/start.sh <cmd>` is the same as `secondlook <cmd>`, with a clean `PYTHONPATH`.

Mentors are around Saturday 10:00–18:00 and Sunday 09:00–15:30. Anything that needs them (Studio cloud training, kit questions) goes into Saturday daytime.

## 0. Before leaving home (Thursday)
| Do | Command | Pass |
|---|---|---|
| Repo on a USB stick and on GitHub | `git bundle create /media/usb/second-look.bundle --all` | The file exists |
| Dev laptop sanity | `pytest && secondlook run --arm mock --bricks 50` | All tests pass; the summary prints |

## 0b. Offline install bundle (build at home, carry on USB)
The venue network may fail, and the robot env needs Python ≥3.12. The bundle installs both envs with **no internet and no sudo**, and changes nothing outside the target folder.

| Do | Command | Pass |
|---|---|---|
| Build (at home, with internet, from a committed tree) | `bash scripts/build_offline_bundle.sh` | Ends with "Done: bundle/second-look-offline (≈380 MB)" |
| Copy to USB | `cp -r bundle/second-look-offline /media/usb/` | `sha256sum -c SHA256SUMS` passes on the stick (run inside that folder) |
| Install on the event laptop | `bash /media/usb/second-look-offline/install.sh ~/second-look` | Prints "imports ok" twice, "SO-101 driver ok", and a doctor line with 0 failed |
| Use it | `cd ~/second-look && SECONDLOOK_PY=.venv-robot/bin/python scripts/start.sh doctor --arm real` | Doctor runs from the bundled env |

What it contains:
- a relocatable CPython 3.12;
- 82 wheels pinned for Ubuntu 24.04 x86_64;
- the code at the commit in `SOURCE_COMMIT`;
- `install.sh`.

Both envs (`.venv` runtime and `.venv-robot`) use the bundled 3.12, which our code supports, so this path does not depend on `intel_dev_env` at all. Tested 2026-12-02 in a fresh `ubuntu:24.04` container with `--network none`: install OK, then the test suite (runtime env 114 passed, robot env 116 passed) and a 300-brick mock run.

If the code changes after the bundle was built, rebuild it. Or copy the new repo next to it and run `.venv/bin/python -m pip install --no-index --no-deps --no-build-isolation -e <repo>`.

## 0a. RUNBOOK dry run (after any change to this file or the CLI)
`.venv/bin/python tests/runbook_dry.py` (also in the test suite as `tests/test_runbook.py`, ≈50 s): every `scripts/start.sh` command below is parsed by the real CLI, every repo path checked, and the 19 that can run unattended are executed on the mock arm with the captured images as cameras; the other 28 (ROI drawing, waypoint recording, camera capture, training, the real arm) are parsed only, with the reason printed. Pass: it ends without "RUNBOOK dry run:" errors.

## 0c. USB payload: what a fresh clone lacks (build at home, carry on USB)
A clone has code only. `bash scripts/make_usb_payload.sh` collects the rest into `usb_payload/` (not in git, ≈1.2 GB on the dev laptop; `MANIFEST.tsv` lists path, bytes and sha256 of every file):

| Piece | From | Size here | Where it goes on the event laptop |
|---|---|---|---|
| Offline install (runtime + robot env) | `bundle/second-look-offline` | 382 MB | see 0b |
| Offline install of the training env (Python 3.11, Anomalib 2.6.0, CPU torch, OpenVINO, NNCF: 88 wheels pinned from the tested `.venv-train`) | `bundle/second-look-train-offline` (`bash scripts/build_offline_train.sh`, ≈5 min with internet) | 600 MB | `bash <usb>/usb_payload/bundle/second-look-train-offline/install_train.sh <repo>` → `<repo>/.venv-train` (43 s here, no network) |
| Inspection models (IR, INT8 IR, metadata; no checkpoints) | `models/<view>/` | 339 MB | `cp -r usb_payload/models/* models/` |
| Backbone weights Anomalib downloads on first training: `wide_resnet50_2.racm_in1k` (PatchCore), `vit_small_patch14_dinov2.lvd142m` (AnomalyDINO), `resnet18.a1_in1k` | `~/.cache/huggingface/hub` | 392 MB | `export HF_HOME=<usb>/usb_payload/hf_home HF_HUB_OFFLINE=1` before `inspect train`, or copy `hf_home/hub/*` into `~/.cache/huggingface/hub/` |
| torchvision ResNet-18 (ACT policy training) | `~/.cache/torch/hub/checkpoints` | 45 MB | `export TORCH_HOME=<usb>/usb_payload/torch_home` or copy into `~/.cache/torch/hub/checkpoints/` |
| Captured inspection images | `data/` | 6.7 MB | `cp -r usb_payload/data .` (only to retrain with the home captures) |

Verified: PatchCore training with an empty Hugging Face cache and no network fails (`LocalEntryNotFoundError`, so it does download the backbone on first use); with `HF_HOME` on the payload and the network blocked it trains (52 s). Training env: verified offline (every proxy pointed at a dead port, `PIP_NO_INDEX`): `install_train.sh` into an empty folder, then PatchCore training with it through `SECONDLOOK_TRAIN_PY` and the payload weights (32 s).

**Using the event laptop's own Python for training** instead of `.venv-train`: `export SECONDLOOK_TRAIN_PY=/path/to/python` (or `--train-python`). That Python must be 3.11 with `anomalib==2.6.0`, `torch` and `torchvision` (CPU builds are enough), `openvino`, `nncf`, `opencv-python-headless`, `pyyaml`, `lightning`, `timm` (exact pins: `scripts/offline/requirements-train.txt`). It does not need `secondlook` installed: the training worker puts the repo's `src/` on `PYTHONPATH`. `scripts/start.sh doctor` → `training env` says PASS or lists what is missing.

If quantization (NNCF INT8) fails, `inspect all` keeps going with the FP16 model, prints `WARNING: quantization failed ...` and exits 0; `metadata.json` has `int8.status: failed` with the error and `report` → "Inspection models" says "quantization FAILED, FP16 used". If that view's `precision` is INT8, set it to FP16 (the warning says so).

## Steps that need sudo on the event laptop
No step in this runbook runs sudo. Three fixes need it, each only if its check fails; ask the organisers first:
1. §2 serial ports / cameras: `Permission denied: /dev/ttyACM0` or `/dev/video*` → `sudo usermod -aG dialout,video,render $USER`, then log out and in (TROUBLESHOOTING).
2. §5 energy per brick: RAPL `energy_uj` is root-only → `sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj` (until reboot). Without it energy stays "not measured"; nothing else is affected.
3. MJPEG camera publisher fails with "Unable to locate turbojpeg" → install `libturbojpeg` (TROUBLESHOOTING). Our own frame sources do not need it.

## 1. Event laptop environment (~22:00)
| Do | Command | Pass |
|---|---|---|
| Which Python and plugins | `conda run -n intel_dev_env python -c "import sys; print(sys.version)"`, then `conda run -n intel_dev_env python -c "import physicalai, physicalai_so101_plugin, openvino as ov; print(ov.Core().available_devices)"` | Prints a version; no ImportError; the list contains `GPU` and `NPU` |
| Get the code | `git clone <repo> ~/second-look` (or `git clone /media/usb/second-look.bundle ~/second-look`) | The directory exists |
| Install into the existing env | `bash scripts/install_event.sh` | Ends with "Done"; no REFUSING line |
| If `physicalai_so101_plugin` failed above (Python 3.11 env) | Use the env that Studio itself runs in (Python ≥3.12): `bash scripts/install_event.sh --python <studio python>` | Doctor shows `package physicalai_so101_plugin: PASS` |
| Preflight | `scripts/start.sh doctor` | No FAIL lines except missing models and arm |

## 2. Hardware identities (~22:30)
| Do | Command | Pass |
|---|---|---|
| Serial ports | `ls -l /dev/serial/by-id/` | Two adapters (leader and follower) |
| Set the follower port | Edit `arm.serial_port` in `config/cell.yaml` to its `/dev/serial/by-id/...` path | — |
| Cameras | `scripts/start.sh cameras list` | Top, wrist and inspection cameras listed with stable by-id paths |
| Set the camera paths | Edit `cameras.inspect.device` and `cameras.top.device` to their by-id paths (the wrist camera belongs to the policy only); check `camera_setup` and `views` match the kit | `scripts/start.sh doctor --pick scripted` and `doctor --pick policy` show `view top source` and `view side source` PASS (scripted: both opened by the loop; policy: top through the policy runtime, side by the loop) |
| Calibration file | Copy the follower's LeRobot calibration JSON (from Studio's calibration) and set `arm.calibration` | `scripts/start.sh doctor --arm real` shows `arm calibration: PASS` |

## 3. Arm, safely (~23:00)
Keep a hand near the power switch. **A software stop is not an emergency stop.**

| Do | Command | Pass |
|---|---|---|
| Connect and read | `scripts/start.sh home save --arm real` (arm in its rest pose) | Prints six numbers; body joints within -100..100 |
| Record poses | `scripts/start.sh waypoints record <name> --arm real` for inspect, above_good, drop_good, above_bad, drop_bad, above_review, drop_review (the third, review bin; only with `bins: 3`, the default), above_pick, pick (move the arm by teleop in Studio, or by hand with torque off, then close Studio before recording) | `scripts/start.sh waypoints list` shows "missing for scripted pick: none" |
| Inspect pose roll | The `inspect` pose must have the wrist roll near one end of its range, so a 180° roll fits | `scripts/start.sh waypoints play inspect home --arm real` |
| Play at reduced speed | `scripts/start.sh waypoints play home above_pick pick above_pick inspect above_good drop_good home --arm real --speed 0.3` | Every first run asks for confirmation; the moves are smooth; no tracking abort |
| Reset procedure | Move the arm away, then `scripts/start.sh home go --arm real` | "moved"; no lag abort |
| Gripper values | At `inspect`: close on a brick and note the gripper value; close on nothing and note it. Set `arm.gripper.on_brick` and `on_nothing` | — |

## 4. Cameras and inspection data (Friday night to Saturday morning)
| Do | Command | Pass |
|---|---|---|
| Lock the inspection camera | Brick held at the inspect pose, then `scripts/start.sh cameras lock --camera inspect` (auto settles, then fixed values are searched to reproduce the auto image) | "locked" brightness and blue/red within tolerance of the reference; "saved". If it reports "exposure alone reaches ...", add light to the cell rather than raising the cap |
| Hold a brick at the inspect pose, pick the ROI | `scripts/start.sh cameras roi --view side`, then open `http://127.0.0.1:8001/` and drag a box | `views[side].roi` set in `cell.yaml` |
| Capture (see DATA_PLAN.md) | `scripts/start.sh capture --view side --split train --label good -n 30 --brick-id B01 --face front` ... | `data/side/{train,val,test}/{good,defect,empty}` filled, each split from separate sessions |
| Wiggle poses | Good-brick train and val captures for the side view use `--arm real`, so the wrist steps through the re-look wiggle poses (DATA_PLAN.md) | Files tagged `_pose-w+8` and `_pose-w-8` exist |
| Train and measure | `scripts/start.sh inspect all --view side` (also `--view top`) | The summary has no SYNTHETIC warning; the wiggle line reads PASS; presence is enabled; benchmark rows for CPU, GPU and NPU |
| Apply placement | Set `views[*].device` and `precision` as recommended | `scripts/start.sh doctor` compile+warm PASS on that device |
| Start-to-first-action | Models placed: `scripts/start.sh startup-bench --arm real --runs 3` (each run does the reset procedure: the arm moves home 6 times) | Prints each run and "cold N s, with the model cache M s"; stored in `startup_bench`; `report` shows it under "Start to first action". With `pick.mode: policy` the policy is included: it compiles into `<cache>/policy` (`.ov_cache/policy` in normal runs) and its load time is listed as model "policy". Dev laptop, ACT sim export: CPU 0.90 s cold → 0.65 s cached, GPU 1.45–3.69 s cold → 0.97–1.18 s cached (cache 96 MB) |
| Camera reference | Arm home, nothing in the inspection area: `scripts/start.sh cameras reref` | "reference for view side: models/camref/side.png". Before every cycle the robot loop compares the empty view with it (background only, ROI masked); a move over `camera_check.max_shift_px` (4 px) pauses the cycle and the dashboard reads "Camera moved, re-reference" |

### Optional: bottom look (4 of 6 faces)
Off by default (`views[bottom].enabled: false` in `cell.yaml`). The bottom view uses the side camera; the arm pitches the wrist so the underside faces it.
| Do | Command | Pass |
|---|---|---|
| Record the pose | Brick held at `inspect`, jog until the underside faces the side camera, then `scripts/start.sh waypoints record inspect_bottom --arm real` | `waypoints list` shows `inspect_bottom` |
| Data and model | `scripts/start.sh capture --view bottom --split train --label good ... --face bottom` (and val/test, defect, empty, as for the side view), then `scripts/start.sh inspect all --view bottom` | `models/bottom/metadata.json` exists; wiggle line PASS |
| Turn it on | In `cell.yaml`: `views[bottom].enabled: true`, `decision.require_faces: 4`, `decision.max_looks: 5` (the config refuses `enabled: true` with `require_faces: 3`) | `up` prints no waypoint error; the dashboard reads 4/6 and the run's `faces_visible` is "4 of 6 faces (studs, front, back, bottom)" |

### Optional: brick-only inspection (`roi_mode: brick`, default `fixed`)
The model then sees only the brick: it is found inside the ROI against the backdrop (the median of the
`train/empty` captures, so capture empty frames), the rest is painted grey and a square is cut around it. Set
`roi_mode: brick` on the view in `cell.yaml`, then retrain: `scripts/start.sh inspect all --view <view>`. The
same crop runs in training, calibration, test, quantize, bench and the run; a model trained the other way
refuses to start ("trained with 'fixed'"). Presence still uses the whole ROI.

Measured on the simulator images (`data_sim`, synthetic defects; PatchCore; same splits):

| View | Mode | val AUROC | val accuracy | test AUROC | test accuracy | test escaped | test false reject |
|---|---|---|---|---|---|---|---|
| side | fixed | 1.00 | 25/25 | 1.00 | 15/16 | 1/8 | 0/8 |
| side | brick | 0.84 | 19/25 | 0.66 | 9/16 | 4/8 | 3/8 |
| top | fixed | 1.00 | 16/16 | 0.95 | 15/16 | 1/8 | 0/8 |
| top | brick | 0.78 | 14/16 | 0.78 | 10/16 | 6/8 | 0/8 |

Brick mode lost here. Reasons seen in the crops: several synthetic marks lie on the gripper or the table next
to the cube, so brick mode correctly masks them out while the labels still count them as defects; in the side
view the jaws differ from the empty frames and come along in varying amounts; scaling every crop to the
brick removes the size cue. Keep `fixed` unless real images with marks on the brick show otherwise
(ONSITE_TODO #33). The `data/side` images (a room scene without a brick) cannot be used for this.

### Optional: staged flow (inspection always in the trained pose)
Off by default (`flow: direct`). With `flow: staged` the pick (policy or scripted) only brings the brick to a fixed
staging mark, a scripted place sets it down flat there, the top look is taken at the mark, and a scripted pick from
the mark presents it to the held views. Measured in the simulator: +16.9 s per brick (stage 14.1 s + pick from the
mark 11.2 s, against a direct pick of 8.4 s), plus 11 s for each re-grasp at the mark.
| Do | Command | Pass |
|---|---|---|
| Mark and waypoints | Tape a mark inside the top camera's view. Brick on the mark, then `scripts/start.sh waypoints record above_mark --arm real`, `... record mark` (jaws around the brick, at set-down height), `... record pick_mark` (where a brick set down at `mark` is gripped from) | `waypoints list` shows all three; `waypoints play above_mark mark above_mark pick_mark above_mark` runs |
| Top ROI and images at the mark | `flow: staged` in `cell.yaml`, then `scripts/start.sh cameras roi --view top` (writes `views[top].staged_roi`), set `views[top].staged_model: models/top_staged`, capture the top view's good/empty/defect images with the brick set down on the mark by the arm, `scripts/start.sh inspect all --view top` | `models/top_staged/metadata.json`; the inspect summary prints the ROI at the mark |
| Run | `scripts/start.sh up --arm real` | Timeline shows "stage" before the top look; the side look follows a pick from the mark |

### If the loop pauses on the scene check
Before each cycle every camera is compared with its reference (`scripts/start.sh cameras reref` takes it: arm home,
views empty, about 1 s of frames; the noise in them sets the tolerances). Each pause has its own chip text; the
alert names the fix.
| Chip | What changed | Fix |
|---|---|---|
| Camera moved, re-reference | the whole image shifted | put the camera back, or Controls → Re-reference camera; ROI off: `recover --view <view>` (below) |
| Lighting changed, check the light | background brightness/colour beyond the calibrated tolerance | restore the light; if it stays: `cameras reref`, then `scripts/start.sh inspect test --view <view>` |
| Camera blocked, clear the view | near-uniform frame | remove what covers the lens, Start |
| Camera frozen, replug the camera | no new frame, or identical frames from a camera that showed sensor noise | replug, `scripts/start.sh cameras list`, Start |
| Bowl moved, put it back | only the `camera_check.bowls` regions changed | bowl back on its mark; if it stays, re-record `drop_good`/`drop_bad`/`drop_review` and `cameras reref` |

Set the bowl regions once: `camera_check.bowls: {top: [[x, y, w, h], [x, y, w, h]]}` in `cell.yaml` (pixel boxes around each bowl in that camera), then `cameras reref`.

### If the camera moved
| Do | Command | Pass |
|---|---|---|
| Camera only nudged, model still fine | Put the camera back, or accept the new pose: dashboard Controls → Re-reference camera (or `scripts/start.sh cameras reref`; with the loop running it asks the loop), then Start | Chip back to "Ready, press Start"; the next cycle runs |
| View changed (ROI no longer on the brick) | Fix the ROI (`cameras roi --view side`), recapture data if needed, then `scripts/start.sh recover --view side` | Prints recapture, retrain, export, recalibrate (and quantize for an INT8 view) with each step's time and `recover side: total N s`. It retrains on the images in `data/`: images from the old camera pose need recapturing first |

## 4c. Baseline milestone (Friday night, before any optimization)

**Record the baseline before changing anything for speed or accuracy** (INT8, device placement, other models): once the first ten real bricks have run and `inspect bench --view side` and `startup-bench --arm real --runs 3` have been measured, run `scripts/start.sh milestone add "baseline"`. It stores the latest benchmark per model and device, median cycle time, energy per brick, busy share per processor, start-to-first-action, and sorting accuracy and escaped defects if an evaluation exists; anything missing is stored as "not measured" with the reason it prints. After each optimization, measure again and `milestone add "<what changed>"`. `scripts/start.sh milestone list` shows them all with the change from the first; `report` draws one line chart per measure (chart 20) and the table under "Milestones".

## 4d. Switch-on ladder (from the first real cycle on)

Turn features on one level at a time. Each level adds to the one before:

| level | what it runs | set by `scripts/start.sh ladder apply <level>` |
|---|---|---|
| L0 | scripted pick, side view with roll, one look per face | pick scripted, flow direct, top and bottom off, no re-look, no re-grasp, require 2 faces, max 2 looks, `roi_mode` fixed, PatchCore |
| L1 | + top view | top on, require 3 faces, max 3 looks |
| L2 | + second look (re-look and re-grasp) | 2 re-looks per face, 2 re-grasps, max 4 looks (the spec defaults) |
| L3 | + policy pick | `pick.mode: policy` (needs `pick.policy_export`) |
| L4 | + staged flow, bottom look, brick-only inspection | flow staged (needs `views[top].staged_roi`), bottom on, `roi_mode: brick` on side and bottom, require 4 faces, max 5 looks |
| L5 | + detect-and-pick, alternative inspection model, shadow twin | **cannot be applied: detect-and-pick and the shadow twin were not built** (ONSITE_TODO #37, #38) |

- Apply: `scripts/start.sh ladder apply L0` (edits `config/cell.yaml` in place, comments kept, checked before saving; a level the cell cannot run yet is refused with the reason and nothing changes).
- Pass: a level is passed when **ten bricks in a row run without error** in one run at that level (no ABORTED or LOST brick, no operator stop, no camera-moved stop). The loop prints `ladder: level L0 passed` and stores the pass with its time (table `ladder_passes`). The level of a run is read from the config itself, so a hand-edited config outside the ladder never passes a level.
- Check: `scripts/start.sh ladder status` lists every level, when it passed and on what (real, sim, mock), and the highest level passed on the real arm.
- **Do not move up a level before the current one has passed on the real arm.** `ladder apply` warns when the level below has not.
- The shipped `config/cell.yaml` is at **L0**. The website never shows a level above the highest level passed on the same arm source (real, sim, mock) plus one; when the config asks for more, the level chip's tooltip and the Command Center say "config is set to Lk".
- **Demo at the highest level that passed** (`ladder status`, last line). If a higher level misbehaves during the event, `ladder apply` the passed level and restart the loop.

## 4e. Website (every session)
| Step | Do | Expect |
|---|---|---|
| Open it | `scripts/start.sh up ...` as usual, then `http://127.0.0.1:8050/` (old page: `/classic`) | Top bar: cell, run state and level, REAL/SIM/MOCK/REPLAY, command box, CPU/iGPU/NPU busy, LIVE with loop rate, Stop |
| Stop | Space (outside a text field) or Esc anywhere, or the red button | The arm holds, as with the classic page |
| Command box | Ctrl K, then e.g. `sort one`, `analyze side`, `why was brick 4 rejected`, `open twin` | Under each answer what was understood, e.g. `explain(brick=4)`. Without `ANTHROPIC_API_KEY` only the fixed commands work (the answer says so). With the key (exported in the shell only, never in a file) other wording goes to Claude, which can only pick one of the same commands; stop never goes through it |
| Rebuild after a front-end change | `cd web && npm ci && npm run build` (Node needed only for this), then `.venv/bin/python scripts/webcheck.py` | `failed_states: 0`; commit `src/secondlook/dash/web_dist/` |
| Control rate | Top bar: `Loop <measured> / <set> Hz`; hover for where the set rate comes from | Set rate = the policy export's fps when a policy is loaded (30 for the Studio demos), else `arm.control_hz` (30 in cell.yaml). Measured should match within 1 Hz on the real arm |
| Processor load | Each bar has two parts: ours (colour) and other programs (grey stripes) | On the event laptop the iGPU should be mostly ours while the policy runs; a large grey part means another program (browser video, desktop effects) is using it |
| Loop cost of the website | `scripts/start.sh loadbench --arm fake --page /twin --cases closed-on,open-on` | Control period p99 change within about 1 ms (dev laptop: +0.37 ms with the Twin open) |

## 5. First real cycle
| Do | Command | Pass |
|---|---|---|
| One brick, scripted pick | `scripts/start.sh up --arm real --pick scripted --bricks 1` | Brick placed in the right bowl; the dashboard shows the looks and the reason |
| Ten bricks | `scripts/start.sh up --arm real --bricks 10` | No aborts; cycle time printed |
| Device activity | Same run: top bar, right of the KPIs | CPU, iGPU and NPU each show a busy share and a temperature, or "not measured". A share marked "ours" is our own inference time on that device (no readable counter, e.g. the Intel iGPU without root); hover for the source |
| Energy per brick | Same run. Before the first brick the loop measures idle package power for `energy.baseline_s` (30 s); keep the arm still and the laptop otherwise idle | Dashboard "Energy / brick" shows a median in J (net of the idle baseline). "not measured: RAPL is root-only" means ONSITE_TODO #6 is not done |
| Sort one brick | With `up` running and idle: the "Sort one brick" button, or `scripts/start.sh ctl sort_one` from a second terminal | One full cycle (pick, looks, decision, place, home), then the state is idle with "finished after brick N" |
| Analyze now | Idle (not stopped), a brick held in front of the inspection camera by hand: `scripts/start.sh ctl analyze` (`--view top` for the top camera) | The arm does not move; the reply and the dashboard show the score and "looks clean / unsure / looks defective / no brick in view"; nothing is sorted. Refused while running or stopped |
| Relax for the night | `scripts/start.sh relax` | The arm is home, then torque is off (it asks first) |

## 6. Saturday: policy and evaluation
- Policy demos and training: `POLICY_PIPELINE.md`. Any Studio export (ACT, SmolVLA, Pi0.5) goes in `pick.policy_export` unchanged; `pick.policy_task` reaches only policies that read text (POLICY_PIPELINE.md section 4). Record 100 "pick and present" demos early on Saturday, while mentors are present.
- Before each training run: `scripts/start.sh dataset check <dataset dir>`; every DROP line names its reason (POLICY_PIPELINE §2). It deletes nothing.
- Scenario set (17 trials, `scenario` and `note` columns say what to lay out): `scripts/start.sh eval sort --arm real --plan config/trial_plan.scenarios.csv`, then the same plan for `eval policy`. Container: the top look is skipped and the brick needs one face fewer (the face panel says so). Multi: lay all bricks of the row group out at once; the auto cycle runs until the top view is empty. Foreign item: expect the reject bowl with "not a known good brick". A pick that fails after the re-grasps stops the loop with "Could not pick, operator needed": clear the cell, press Start. The 5-trial distractor set is `config/trial_plan.clutter.csv`. The report has a "Per scenario" table. Tilted: brick on a 10–15° wedge. Occluded: a box hides part of the brick from the top camera, so the top look is skipped as for container. "Brick lost" (the gripper closed on the brick, the inspection spot shows none): the arm goes home and the loop continues; pick the brick up from the table or floor and put it back later.
- Evaluation: `cp config/trial_plan.example.csv config/trial_plan.csv` (edit brick ids and cells to the bricks you have), `scripts/start.sh eval sort --arm real --plan config/trial_plan.csv`, then `scripts/start.sh eval policy --arm real --plan config/trial_plan.csv --checkpoint act-25 --demos 25` (repeat for 50 and 100), then `scripts/start.sh report`.
- Submission: `scripts/start.sh pack` → `submission/secondlook_submission.zip` (README, PREPARED.md, report with charts and JSON, deck, the database as SQL dump + CSV per table; report and deck are built first if missing). PREPARED.md splits the git history at Friday 2026-12-04 22:00 local time (`--cutoff` to change) and says if anything was uncommitted: commit first.
- Inspection model: `inspection.model` in `cell.yaml` (default `patchcore`; `secondlook inspect models` lists what is supported and why others are not; measured comparison in `docs/INSPECTION_MODELS.md`). Changing it needs `inspect all --view <v>` again; the runtime only loads the exported IR.
- Slide deck: `scripts/start.sh report --out reports`, then `scripts/start.sh deck --report reports --clips clips --out reports/deck.html`. One HTML file with everything embedded (opens offline); ←/→ move, F full screen. Name clips after the slide they belong on: `title`, `problem`, `handling`, `second_look`, `live`, `scenario`, `chips`, `data`, `limits`, `next` (e.g. `live_1.mp4`); others go to "live". iPhone HEVC clips are converted to H.264 with ffmpeg (cached in `reports/deck_clips/`). Missing numbers read "not measured".
- Benchmark charts for the slides (`report` draws them, 1600x900): set `event_host:` in `cell.yaml` to the output of `hostname` first, so charts measured here say "MEASURED on the event laptop" and anything carried over from the dev laptop says "LAPTOP DATA". Measure: `scripts/start.sh inspect bench --view side --sustained-s 100 --policy-xml <policy>/act.xml --policy-device GPU` (latency, distribution, peak temperature, alone vs policy), `scripts/start.sh startup-bench --arm real --runs 3` (cold vs cached). Energy charts stay "not measured" until the RAPL counter is readable (ONSITE_TODO, one-time fix). `summary.md` → "Benchmark charts" lists each chart and why any is not measured.
- Loop timing under load: every run stores its control period (median, p99, max), the age of each camera frame when used and dropped frames per camera (table `loop_timing`; `report` → "Loop timing" and chart 19; mock runs say "not measured"). Before the demo, with the arm clear: `scripts/start.sh loadbench --arm real --seconds 30 --policy-device GPU` (the arm moves home ↔ inspect for 4 × 30 s; front end closed and open with a headless Chrome, models off and on) prints the change in control period and in policy latency. Dev laptop, sim arm, 15 s per case, policy on CPU: control p99 20.6 ms (closed, off) → 22.3 (closed, on) → 23.3 ms (open, on), median 20.0 ms in all four; policy latency median 86 → 85 ms, p99 134 → 146 ms with the front end open. If p99 is more than 5 ms over the target with the front end open, close the browser on the robot laptop and watch from another machine.

## 7. Demo fallback
If the arm misbehaves during judging: `scripts/start.sh replay --run <best run id>` drives every dashboard panel from a stored run. The REPLAY badge stays visible.
