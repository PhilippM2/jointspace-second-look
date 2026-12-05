# Station flow: inspect the brick on the table, then pick and sort

`flow: station` in `config/cell.yaml`. Why: a brick held in the gripper pivots in the claw, so each pick shows
the camera a different face at a different angle. On the pick station it lies flat, in one place, every time.

## The cycle

```
PARK (pick_station.park, default home)  ->  station empty?  --yes-->  "Station empty", look again every second
        |no
LOOK 1 (face "front")  ->  decide (GOOD / DEFECTIVE / unsure band)
        |unsure and decision.max_looks >= 2 (ladder L1)
        +-> pick -> grasp check -> lift -> roll wrist decision.roll_deg (90) -> set down turned -> open
            -> above_pick -> PARK -> LOOK 2 (face "side") -> decide over both looks (per_face_median)
final verdict -> pick -> grasp check -> above_pick -> above_<bin> -> drop_<bin> -> open -> above_<bin> -> PARK
```

- **Bins** come from `final_bin` as before: GOOD to good; a clear defect to bad; still unsure after the allowed looks, or not a known brick, to review (`bins: 3`).
- **Grasp check** compares the closed gripper with `arm.gripper.on_brick` and `on_nothing`.
  - A missed grasp opens the gripper, returns to above_pick and retries once (`pick_station.grasp_retries`).
  - A second miss pauses the loop with **MISSED PICK** on the dashboard. Re-place the brick, then press Start.
- **Station empty:** the model's presence check, a difference against the median empty-station image built from the `--label empty` captures.
  - Without empty captures the check is off and `doctor` warns.
  - The look taken for this check is reused as look 1, so there is no second capture.
- **Second look and the per-face rule:** the brick score is the worst face median.
  - A clear defect on the turned side moves an unsure brick to the bad bin.
  - A clean side does **not** clear an unsure front: the brick still goes to review.
  - That is the existing rule. Changing it is a decision-logic change, and was not made.

## Ladder (station levels)

| Level | What | Sets |
|---|---|---|
| L0 | one look of the brick on the station | flow station, side view before_pick, max_looks 1, require_faces 1, roll_deg 90 |
| L1 | + second look when unsure | decision.max_looks 2 |

`secondlook ladder apply L1` turns the second look on; `secondlook ladder apply L0` turns it off. Levels L2 to L5
belong to the held design and are refused for `flow: station`.

## Park pose

The arm parks at `home` before every look. If `home` shows in the inspection camera's picture, teach a pose
that does not and name it `clear` (`secondlook waypoints teach --arm real`, type `clear`), then set
`pick_station.park: clear`.

## Data

`secondlook capture --view side ...` with the brick on the station and the arm parked. Leave out `--arm`: it is refused
for this view. `--face front` is the first side, `--face side` the side after a 90° turn. A 2x2 brick's four sides are
alike, so one model serves all of them. `--interval 2` (or more) counts down "TURN THE BRICK NOW" between frames.
Empty-station images (`--label empty`, station clear, arm parked) make the presence reference.
