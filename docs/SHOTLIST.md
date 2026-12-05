# Shot list (backup video and pitch)

Film everything on Saturday, when the cell works, and again on Sunday morning if anything improves. Use a phone in landscape at 1080p / 30 fps, locked exposure, on a tripod or clamp. Record 10 s of extra footage before and after every action.

| # | Clip | How | Length | Must show |
|---|---|---|---|---|
| 1 | **Hero shot of the cell** | Slow push-in from the side, arm at home, bricks and both bowls in frame, dashboard screen visible behind | 8–10 s | The whole station at a glance |
| 2 | **One-take sorting run** | Fixed wide shot, `scripts/start.sh up --arm real --bricks 6`, no cuts | 1–2 min | Pick, top and side looks, roll, a GOOD and a DEFECTIVE placed in the right bowls |
| 3 | **Second-look catch** | Close-up of the side camera's view and the arm. A brick whose defect is on the **back** face: the first look is clean or unsure, the arm rolls 180°, the second look catches it | 20–30 s | The roll, the verdict card changing to DEFECTIVE, the reason sentence ("clear defect on face 2"), the alert |
| 4 | **Dashboard live** | Screen recording (OBS / `ffmpeg -f x11grab`) during clip 2 | 1 min | KPI strip with intervals, camera with heatmap, faces checked, verdict and score axis, cycle timeline with chip lanes, twin moving |
| 5 | **Physical AI Studio during training** | Screen recording: dataset with episodes per task, `secondlook studio jobs --follow` in a terminal, the training curve | 30 s | Demos to policy, 25/50/100 subsets |
| 6 | **Operator controls** | Press Space mid-move: the arm holds. Then Reset to home | 15 s | Safety is real |
| 7 | **Honest limit** | Hold a brick with a defect on a jaw face up to the side camera, then show the dashboard's "3/6 faces" panel | 10 s | We state the limit openly |

Backup for the demo: `scripts/start.sh replay --run <best run>` drives the dashboard from a stored run (REPLAY badge visible). Record clip 4 from a replay if the live run fails.

## Converting phone video (needed)
Phones record HEVC (H.265), which browsers do not play. Convert every clip to H.264 before putting it in the slides:

```bash
ffmpeg -i IMG_1234.MOV -c:v libx264 -preset slow -crf 20 -pix_fmt yuv420p -c:a aac -b:a 128k -movflags +faststart clip03_second_look.mp4
```

Check it with `ffprobe clip03_second_look.mp4 2>&1 | grep Video`; it should report `h264`. Then open it in the browser before the pitch.
