# Submission: Second Look (Team Joint Space)

Team: Philipp, Aryan, Youness · Intel Physical AI Challenge, Zürich, 4–6 Dec 2026
Repo: https://github.com/PhilippM2/jointspace-second-look

## One paragraph
Second Look is a quality cell on one Intel Core Ultra laptop. A Duplo brick lies on a pick station; a side RealSense camera scores it with Anomalib 2.7 PatchCore (trained on 289 images of good bricks only, no defect samples). The verdict becomes the task of a task-conditioned ACT policy trained in Intel Physical AI Studio, which picks the brick with the SO-101 and puts it in the right bowl: good to blue, defect to pink, and unsure (score within 0.5 ± 0.08) to a green review bowl instead of a guess. Inspection runs on the iGPU (INT8, 12 ms), the policy on the NPU (2.0 ms per 60-step chunk, +0.8 W at the 30 Hz control rate), all through OpenVINO. A live dashboard shows every decision, its score, heatmap and reason.

## Closed loop
PERCEIVE side camera → DETECT Anomalib score, label and heatmap (iGPU) → REASON verdict as the ACT task index ("put the brick in the pink bowl") → ACT SO-101 follows 60-step action chunks → OPTIMIZE OpenVINO on NPU / iGPU / CPU, latency and power logged per stage.

## Measured on the event laptop (Core Ultra X9 388H)
| What | Result |
|---|---|
| Anomalib inspection | 12 ms per image, iGPU INT8 |
| ACT policy, 60-step chunk | NPU 2.0 ms · iGPU 1.8 ms · CPU 33.2 ms |
| ACT training, 40k steps, 76 teleop demos | 2 h 47 min on the laptop's Arc iGPU (XPU), no cloud GPU |
| Package power | idle 1.3 W · policy on NPU at 30 Hz +0.8 W · Anomalib flat out 28 W = 0.14 J per image |
| Peak package temperature | 61 °C live run · 73 °C full iGPU stress |
| Live runs, centred bricks | 5/5 in the bowl the verdict asked for · 3/3 defects caught, 0 escaped · 17 s per cycle (look + verdict 0.2 s) |

## Beyond the baseline
- Three verdicts instead of two: a review bowl for borderline scores (human in the loop).
- One policy for three bowls: the Anomalib verdict is the policy's task (structured signal).
- Trained the policy on the laptop's own Arc iGPU; the NPU runs it while the iGPU inspects.
- Bring your own defect: a brick marked with tape went to pink without any defect training data.

## Honest limits
The policy learned from demos with the brick in one spot; shifted 2–3 cm it misses. More varied demos fix that. The camera sees one face of the brick per look.

## Videos
1. Full cycle, good brick → blue
2. Taped defect brick → pink
3. Dashboard: score, heatmap, decision path
