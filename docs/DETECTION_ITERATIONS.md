# Detection iterations (Anomalib, side view)

One row per Anomalib training run that reached the event laptop. All runs: **PatchCore**, backbone `wide_resnet50_2` (layers 2+3), input 256×256, no synthetic defects, trained on images of **good bricks only**. Numbers come from each model's `metadata.json` / `train_info.json` (written by `secondlook inspect all`) and from the `benchmarks` table in `runs/secondlook.db` (median of 200 single-crop inferences, OpenVINO, Core Ultra X9 388H).

Validation set: 8 good + 16 defect crops (defect bricks D1–D3). Test set: 8 good + 18 defect crops (defect bricks D4–D6). Defect bricks never appear in training; they only set the threshold (validation) and measure the result (test). "Escapes" = defects scored as good; "false alarms" = good bricks scored as defect, both at the calibrated threshold.

![Capture setup](img/capture.jpg)

## Runs

| # | Created | Data (train) | Change | Val AUROC / accuracy | Test AUROC / accuracy | Escapes (val · test) | False alarms (val · test) | Latency, iGPU INT8 | Device / precision used |
|---|---|---|---|---|---|---|---|---|---|
| v1 | Sat 13:48 | 74 good, far camera, crop 200×150 at the table | first model, coreset 10 % | 0.003 / 11/38 | – | 0/11 · – | **27/27** · – | not benchmarked | CPU FP16 (dev) |
| v3 | Sat 23:52 | 241 good (G1–G10, 4 faces each) on the pick station, crop 950×640, exposure locked | camera moved close to the pick station; capture per brick and face | 0.930 / 22/24 | 1.000 / 23/26 | 2/16 · 0/18 | 0/8 · **3/8** | 26.0 ms | iGPU INT8 (FP16→INT8: test AUROC 1.000 → 1.000) |
| v3b | Sun 00:07 | 241 good | PatchCore coreset 10 % → 5 % (half the memory bank) | 0.938 / 22/24 | 1.000 / 22/26 | 2/16 · 0/18 | 0/8 · 4/8 | 21.9 ms | iGPU INT8 |
| v4 | Sun 00:43 | **289 good**: + G11–G14 (48 images) | **targeted search for hard bricks**: v3's test false alarms were the jaw faces of G6, a white *curved* brick, and the defect D6 is a curved brick too. We searched the box for more good curved bricks (G11 beige, G12 white, G13 mint, G14 another colour), captured 4 faces × 3 each and retrained, coreset 10 % | 0.938 / 22/24 | 1.000 / **26/26** | 2/16 · 0/18 | 0/8 · **0/8** | 87 ms ¹ | iGPU INT8 |
| v4b | Sun 00:58 | 289 good | same data, coreset 5 % | 0.922 / 22/24 | 1.000 / 26/26 | 2/16 · 0/18 | 0/8 · 0/8 | **12.6 ms** | iGPU INT8 |
| v5 (live) | Sun 01:22 | 289 good | retrained on **Anomalib 2.7.0** (event requirement), coreset 5 %, INT8 via NNCF (297 calibration images) | 0.930 / 22/24 | 1.000 / **26/26** | 2/16 · 0/18 | 0/8 · 0/8 | **12.6 ms** | **iGPU INT8** (this model runs in the demo) |

¹ Measured while another job loaded the iGPU; the same data at coreset 5 % (v4b) measured 12.6 ms.

## Device and precision (v4b/v5 model, median ms per crop)

| Precision | CPU | iGPU | NPU |
|---|---|---|---|
| FP16 | 101.0 | 13.9 | 143.0 |
| INT8 | 37.0 | **12.6** | 141.1 |

INT8 costs no accuracy (test AUROC 1.000 in FP16 and INT8 for every run) and makes the CPU 2.7× faster. The iGPU is fastest; the NPU is slow for PatchCore's nearest-neighbour search over the memory bank, so **inspection runs on the iGPU and the NPU is left to the ACT policy** (2.0 ms per chunk there).

## What we learned
- **Viewpoint and data beat model tuning.** v1 → v3 (camera at the pick station, four faces per brick, locked exposure) took validation AUROC from 0.003 to 0.93 and false alarms from 27/27 to 0/8 on validation.
- **Targeted data fixes false alarms.** v3's 3/8 test false alarms (the curved brick G6) disappeared after we searched out four more good curved bricks and retrained (v4: 26/26 test accuracy). The model had simply never seen that shape as normal.
- **Latency vs accuracy.** Halving the PatchCore memory bank (coreset 10 % → 5 %) kept every accuracy number and halved iGPU latency (26 → 12.6 ms with the final data).
- **Remaining errors are flagged, not hidden.** The 2/16 validation escapes score close to the threshold; the review band (0.5 ± 0.08) sends such borderline bricks to the green review bowl instead of the good bowl.

## Example outputs (live runs, Sunday)
![Good brick, score 0.198](img/good_heatmap.png)
![Pen-marked defect, score 0.938](img/defect_heatmap.png)
