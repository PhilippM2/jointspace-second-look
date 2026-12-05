# Data plan

## Inspection images (per view: `top`, `side`)

**Bricks:**
- 12 good bricks, B01–B12.
- 12 defective bricks, B13–B24, with marker-drawn defects: two on each of the six faces. The jaw and bottom faces are included on purpose: they measure the 3-of-6 coverage limit honestly.
- Write the brick ID on the bottom face, where neither view sees it.

**Re-look wiggle poses.** A re-look rolls the wrist by ±`decision.relook_wiggle_deg` (8°) and looks again. Every good-brick **train** and **val** capture for the side view must therefore include those poses. Hold the brick in the gripper at `inspect`, then let the capture tool step the wrist:

```bash
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B01 --face front --session tr1 --arm real
```

Frames cycle through base, +8° and −8°, and are tagged `_pose-base`, `_pose-w+8` and `_pose-w-8`. `inspect all` ends with a wiggle check, which must read PASS.

**Splits are separate capture sessions, never a random split of one session.** Burst frames are near-duplicates, so a random split would leak them across splits.

| Split | Session | Good | Defect | Empty | Purpose |
|---|---|---|---|---|---|
| train | Saturday morning, bricks B01–B08 | 8 bricks × 2 faces × 15 = 240 | none | 30 (the real inspection setup: arm at the `inspect` waypoint, gripper OPEN, no brick; `waypoints goto inspect`, then open the jaws) | PatchCore memory bank; presence reference |
| val | Saturday midday, bricks B09–B10 good, B13–B18 defective | 2 × 2 × 10 = 40 | 6 × 10 = 60 | 15 | Threshold, margin, presence threshold |
| test | Saturday afternoon, bricks B11–B12 good, B19–B24 defective | 2 × 2 × 10 = 40 | 6 × 10 = 60 | 15 | Reported metrics only; never used for tuning |

Commands (side view; the top view has the brick on the table):

```bash
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B01 --face front --session tr1
scripts/start.sh capture --view side --split train --label empty -n 30 --session tr1
scripts/start.sh capture --view side --split val --label defect -n 10 --brick-id B13 --face front --session va1
```

Lock the camera controls and fix the ROI **before** the first capture. A changed ROI or exposure means recapturing.

**Top view: studs up and studs down, on two surfaces.** The top view sees the brick lying on the table, and a
brick can lie either way up; the scenario set also changes the surface. So the top view's good images cover
both orientations on both surfaces (the white board and the second surface used in the `surface` scenario):

| Split | Studs up, white board | Studs down, white board | Studs up, 2nd surface | Studs down, 2nd surface |
|---|---|---|---|---|
| train | 8 bricks × 10 = 80 | 8 × 10 = 80 | 8 × 5 = 40 | 8 × 5 = 40 |
| val | 2 × 5 = 10 | 2 × 5 = 10 | 2 × 5 = 10 | 2 × 5 = 10 |
| test | 2 × 5 = 10 | 2 × 5 = 10 | 2 × 5 = 10 | 2 × 5 = 10 |

Empty-table images for the presence reference: 20 per surface. Record the orientation and surface in the
capture notes (`--face studs` for studs up, `--face bottom` for studs down; `--session` names the surface,
e.g. `tr1-white`, `tr1-wood`).

```bash
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B01 --face studs --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B01 --face bottom --session tr1-white
scripts/start.sh capture --view top --split train --label empty -n 20 --session tr1-wood
```

## Scored trials
- `config/trial_plan.csv` (copy `trial_plan.example.csv`): 48 trials, the 24 bricks twice, each on a table cell.
  Optional columns `scenario` (plain, container, multi, distractor, surface, foreign_item; blank = plain) and
  `note` (what exactly is on the table). The report shows sorting accuracy and pick success per scenario.
- `config/trial_plan.scenarios.csv`: 13 trials covering every scenario (foreign items have truth defective, no face).
- `config/trial_plan.clutter.csv`: 5 distractor trials (second brick, screw, paper scrap, tape roll, cable), 2 defective, 2 on unseen cells.
- Cells A1–B3 are "seen" (used while recording demos). C1–C3 are "unseen".
- `eval sort` stores the truth and the defect face with each result.
- `eval policy` uses the same plan per checkpoint: 25, 50 and 100 demos.

## Demonstrations (see POLICY_PIPELINE.md)
- Brick positions vary over cells A1–B3 only. C1–C3 stay unseen for the generalisation test.
- Record in Physical AI Studio. The episode order is kept, so the first 25 and first 50 are proper subsets:
  record in the order of the table below, cycling through the scenarios (plain first), not one scenario block after another.

**Recording plan: 180 demos over seven scenarios.** The instruction text is what the operator types as the
episode's task in Studio; text policies (SmolVLA, Pi0.5) read it, ACT ignores it. The original 150 (first five
rows) stay first in the order, so a 150-demo subset is the plan as it was; tilted and occluded are the last 30.

Demos are recorded with **two cameras: top and wrist** (`pick.policy_cameras`). The side (inspection) camera is not part of the policy: the robot loop opens it itself to see when the brick is presented and to take the looks. An episode ends with the brick held in front of the side camera.

| Scenario | Demos | of which dimmed | Instruction text | Scene |
|---|---|---|---|---|
| plain | 70 | 23 | "Pick up the brick and hold it in front of the side camera." | one brick on a clear white board, cells A1–B3 |
| container | 25 | 8 | "Pick up the brick from the tray and hold it in front of the side camera." | open tray (walls about 1.5 cm) on the cell, brick inside |
| multi | 20 | 7 | "Pick up one brick and hold it in front of the side camera." | 2–4 bricks on the board at once; one demo per pick, until the table is empty |
| distractor | 20 | 7 | "Pick up the brick, not the other objects, and hold it in front of the side camera." | brick plus a screw, tape roll, cable or paper scrap within 10 cm |
| surface | 15 | 5 | "Pick up the brick and hold it in front of the side camera." | brick on the second surface (wood board or felt mat) |
| tilted | 15 | 5 | "Pick up the tilted brick and hold it in front of the side camera." | brick on a 10–15° wedge (folded card or a book edge) on the cell |
| occluded | 15 | 5 | "Pick up the partly hidden brick and hold it in front of the side camera." | a box or cup hides one side of the brick from the top camera; the jaws' approach stays clear |
| **total** | **180** | **60** | | |

**Dimmed light, one third of every scenario.** Every third demo of each scenario (the 3rd, 6th, 9th, ...) is
recorded with the room light dimmed: the cell lamp off, ceiling light only (or the lamp turned away). Put
`dim` in the episode's notes in Studio. Same instruction text. The cameras do not move, so no re-reference is
needed; but the cell loop's scene check would pause on "Lighting changed", so record the dimmed demos with the
loop stopped.

`foreign_item` is not recorded: the policy should pick whatever lies there, and the inspection rejects it.


## Mock and synthetic data
- Mock runs store `source = mock`. Every chart and dashboard view built from them says MOCK DATA.
- Synthetic defects (dev only) are marked `SYNTHETIC` in the capture manifest. The model metadata carries `synthetic_defects: true`, and the inspect summary prints a warning.
