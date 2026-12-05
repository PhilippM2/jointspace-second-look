# Capture checklist for tonight

Made from `docs/DATA_PLAN.md`. Work through it top to bottom and tick each box. Counts and bricks are
the plan's. The plan spreads the splits over Saturday morning, midday and afternoon. Tonight they run back to back,
but each split stays a **separate session** (its own `--session`), never one session split afterwards.

Bricks: good **B01–B12**, defective **B13–B24** (marker defects, two on each of the six faces). ID on the bottom face.

## 0. Before the first capture (once)

- [ ] Physical AI Studio is **closed** (it holds the cameras and the arm).
- [ ] Cameras present: `scripts/start.sh cameras list`. top = by-path `…usb-0:1.3.3…`, inspect = `…usb-0:1.4…`.
- [ ] The side view looks at the **pick station** (flow: station, docs/STATION.md): the brick lies on the taped square
      under the `pick` waypoint, the arm is parked at `home` (or `clear`) and out of the picture. No `inspect` waypoint is needed.
- [ ] Brick on the station, arm parked, lock the inspection camera: `scripts/start.sh cameras lock --camera inspect` → "locked", "saved".
- [ ] Lock the top camera the same way: `scripts/start.sh cameras lock --camera top`.
- [ ] Brick on the station, set the side ROI: `scripts/start.sh cameras roi --view side` → open http://127.0.0.1:8001/ and drag the box around the station square.
- [ ] Do not touch lights, camera mounts, exposure or the ROI after this point. Any change means recapturing.

No command here moves the arm. To vary the view of one side, add `--interval 2`: between frames the terminal counts
down "TURN THE BRICK NOW" and then "hold still" (nudge the brick a few degrees, keep it on the square).

Order: side train → top train → side val → top val → side test → top test.

## Side view · train (session `tr1`)

Brick lying on the pick station, arm parked; turn it 90° by hand for the `side` commands. Good: 8 bricks × 2 faces × 15 = 240. No defects in this split. Empty: 30.

```bash
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B01 --face front --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B01 --face side --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B02 --face front --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B02 --face side --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B03 --face front --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B03 --face side --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B04 --face front --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B04 --face side --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B05 --face front --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B05 --face side --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B06 --face front --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B06 --face side --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B07 --face front --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B07 --face side --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B08 --face front --session tr1
scripts/start.sh capture --view side --split train --label good -n 15 --brick-id B08 --face side --session tr1
# empty: nothing on the station, arm parked
scripts/start.sh capture --view side --split train --label empty -n 30 --session tr1
```

- [ ] side train done. The summary line shows good=240 empty=30

## Top view · train (sessions `tr1-white`, `tr1-wood`)

Brick lying on the table under the top camera. Studs up = `--face studs`, studs down = `--face bottom`. 2nd surface = the wood board or felt mat of the `surface` scenario (rename `-wood` if you use felt).
Good: 240 (('studs', 'white') 8×10, ('bottom', 'white') 8×10, ('studs', 'wood') 8×5, ('bottom', 'wood') 8×5).

```bash
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B01 --face studs --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B02 --face studs --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B03 --face studs --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B04 --face studs --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B05 --face studs --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B06 --face studs --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B07 --face studs --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B08 --face studs --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B01 --face bottom --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B02 --face bottom --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B03 --face bottom --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B04 --face bottom --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B05 --face bottom --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B06 --face bottom --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B07 --face bottom --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 10 --brick-id B08 --face bottom --session tr1-white
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B01 --face studs --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B02 --face studs --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B03 --face studs --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B04 --face studs --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B05 --face studs --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B06 --face studs --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B07 --face studs --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B08 --face studs --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B01 --face bottom --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B02 --face bottom --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B03 --face bottom --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B04 --face bottom --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B05 --face bottom --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B06 --face bottom --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B07 --face bottom --session tr1-wood
scripts/start.sh capture --view top --split train --label good -n 5 --brick-id B08 --face bottom --session tr1-wood
# empty table, 20 per surface (presence reference)
scripts/start.sh capture --view top --split train --label empty -n 20 --session tr1-white
scripts/start.sh capture --view top --split train --label empty -n 20 --session tr1-wood
```

- [ ] top train done. The summary line shows good=240 empty=40

## Side view · val (session `va1`)

Brick lying on the pick station, arm parked; turn it 90° by hand for the `side` commands. Good: 2 bricks × 2 faces × 10 = 40. Defect: 6 bricks × 10 = 60. Empty: 15.

```bash
scripts/start.sh capture --view side --split val --label good -n 10 --brick-id B09 --face front --session va1
scripts/start.sh capture --view side --split val --label good -n 10 --brick-id B09 --face side --session va1
scripts/start.sh capture --view side --split val --label good -n 10 --brick-id B10 --face front --session va1
scripts/start.sh capture --view side --split val --label good -n 10 --brick-id B10 --face side --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B13 --face front --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B13 --face side --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B14 --face front --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B14 --face side --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B15 --face front --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B15 --face side --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B16 --face front --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B16 --face side --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B17 --face front --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B17 --face side --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B18 --face front --session va1
scripts/start.sh capture --view side --split val --label defect -n 5 --brick-id B18 --face side --session va1
# empty: nothing on the station, arm parked
scripts/start.sh capture --view side --split val --label empty -n 15 --session va1
```

- [ ] side val done. The summary line shows good=40 defect=60 empty=15

## Top view · val (sessions `va1-white`, `va1-wood`)

Brick lying on the table under the top camera. Studs up = `--face studs`, studs down = `--face bottom`. 2nd surface = the wood board or felt mat of the `surface` scenario (rename `-wood` if you use felt).
Good: 40 (('studs', 'white') 2×5, ('bottom', 'white') 2×5, ('studs', 'wood') 2×5, ('bottom', 'wood') 2×5).

```bash
scripts/start.sh capture --view top --split val --label good -n 5 --brick-id B09 --face studs --session va1-white
scripts/start.sh capture --view top --split val --label good -n 5 --brick-id B10 --face studs --session va1-white
scripts/start.sh capture --view top --split val --label good -n 5 --brick-id B09 --face bottom --session va1-white
scripts/start.sh capture --view top --split val --label good -n 5 --brick-id B10 --face bottom --session va1-white
scripts/start.sh capture --view top --split val --label good -n 5 --brick-id B09 --face studs --session va1-wood
scripts/start.sh capture --view top --split val --label good -n 5 --brick-id B10 --face studs --session va1-wood
scripts/start.sh capture --view top --split val --label good -n 5 --brick-id B09 --face bottom --session va1-wood
scripts/start.sh capture --view top --split val --label good -n 5 --brick-id B10 --face bottom --session va1-wood
```

- [ ] top val done. The summary line shows good=40

## Side view · test (session `te1`)

Brick lying on the pick station, arm parked; turn it 90° by hand for the `side` commands. Good: 2 bricks × 2 faces × 10 = 40. Defect: 6 bricks × 10 = 60. Empty: 15.

```bash
scripts/start.sh capture --view side --split test --label good -n 10 --brick-id B11 --face front --session te1
scripts/start.sh capture --view side --split test --label good -n 10 --brick-id B11 --face side --session te1
scripts/start.sh capture --view side --split test --label good -n 10 --brick-id B12 --face front --session te1
scripts/start.sh capture --view side --split test --label good -n 10 --brick-id B12 --face side --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B19 --face front --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B19 --face side --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B20 --face front --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B20 --face side --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B21 --face front --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B21 --face side --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B22 --face front --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B22 --face side --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B23 --face front --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B23 --face side --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B24 --face front --session te1
scripts/start.sh capture --view side --split test --label defect -n 5 --brick-id B24 --face side --session te1
# empty: nothing on the station, arm parked
scripts/start.sh capture --view side --split test --label empty -n 15 --session te1
```

- [ ] side test done. The summary line shows good=40 defect=60 empty=15

## Top view · test (sessions `te1-white`, `te1-wood`)

Brick lying on the table under the top camera. Studs up = `--face studs`, studs down = `--face bottom`. 2nd surface = the wood board or felt mat of the `surface` scenario (rename `-wood` if you use felt).
Good: 40 (('studs', 'white') 2×5, ('bottom', 'white') 2×5, ('studs', 'wood') 2×5, ('bottom', 'wood') 2×5).

```bash
scripts/start.sh capture --view top --split test --label good -n 5 --brick-id B11 --face studs --session te1-white
scripts/start.sh capture --view top --split test --label good -n 5 --brick-id B12 --face studs --session te1-white
scripts/start.sh capture --view top --split test --label good -n 5 --brick-id B11 --face bottom --session te1-white
scripts/start.sh capture --view top --split test --label good -n 5 --brick-id B12 --face bottom --session te1-white
scripts/start.sh capture --view top --split test --label good -n 5 --brick-id B11 --face studs --session te1-wood
scripts/start.sh capture --view top --split test --label good -n 5 --brick-id B12 --face studs --session te1-wood
scripts/start.sh capture --view top --split test --label good -n 5 --brick-id B11 --face bottom --session te1-wood
scripts/start.sh capture --view top --split test --label good -n 5 --brick-id B12 --face bottom --session te1-wood
```

- [ ] top test done. The summary line shows good=40

## Totals

| View | Split | Good | Defect | Empty | Bricks |
|---|---|---|---|---|---|
| side | train | 240 | 0 | 30 | B01–B08 |
| side | val | 40 | 60 | 15 | B09–B10 good, B13–B18 defective |
| side | test | 40 | 60 | 15 | B11–B12 good, B19–B24 defective |
| top | train | 240 | 0 | 40 | B01–B08 |
| top | val | 40 | 0 | 0 | B09–B10 |
| top | test | 40 | 0 | 0 | B11–B12 |

Afterwards (not part of capturing): `scripts/start.sh inspect all --view side` must end with the wiggle check PASS.

## Where this checklist goes beyond DATA_PLAN.md (decide before you start)

1. **Defect faces.** The plan gives 10 images per defective brick but no face. On the station the camera sees one side, and after a 90° turn the next (`--face side`); a 2x2 brick's sides are alike, so one model serves all four. Each defective brick is captured as 5 front + 5 side, with a marked side toward the camera. That still totals 10 per brick and 60 per split.
2. **No wiggle poses.** The brick lies still on the station; the re-look wiggle of the held design is gone, and so is `--arm`. `inspect all` reports the wiggle check as NOT USED for this view.
3. **Top view has no defect images** in the plan. `inspect calibrate` on the top view will then fall back to "no val defects: 1.10 × max val good (UNVALIDATED)", and its missed-defect rate stays unmeasured. To validate it, add defect captures for the top view (B13–B18 val, B19–B24 test, studs up and studs down).
4. **Top-view empties** are given only as "20 per surface". They are placed in train (the presence reference). Val and test have none for the top view.
5. The `inspect` waypoint and the side ROI do not exist yet. They are in step 0.
