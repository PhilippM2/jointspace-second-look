# Inspection models (`inspection.model` in cell.yaml)

> 2026-12-05: the training env now pins **Anomalib 2.7.0** (event requirement, DECISIONS #74). The table below was measured on 2.6.0 and must be redone after retraining.

Anomalib 2.6.0 (the training env) has 36 model classes. The cell can use a model only if it trains on our
crops, exports to OpenVINO with a `pred_score` and an `anomaly_map` the size of the 256×256 input, and runs on
the event laptop's devices. `secondlook inspect models` prints the allowed list; the config refuses anything else
with the reason.

Measured 2026-12-04 on the dev laptop (Ryzen 5 5600H CPU, NVIDIA RTX 3050 as OpenVINO "GPU", no NPU), sim
side-view data (`data_sim`, 30 train images; val and test from `secondlook inspect`), one run each. Latency: median of 20
single-crop inferences of the FP16-compressed IR, after 2 warm-up runs, own pre-processing excluded.

| model | status | train | export | val / test AUROC | test accuracy | CPU latency | GPU | NPU | downloads on first training |
|---|---|---|---|---|---|---|---|---|---|
| `patchcore` (default) | allowed | 50 s | 16 s | 1.00 / 1.00 | 15/16 (94%, Wilson 72–99%) | 122 ms | compile fails ¹ | not measured (no NPU here) | `timm/wide_resnet50_2.racm_in1k`, 264 MB ² |
| `anomaly_dino` | allowed | 40 s (1 epoch) | 15 s | 1.00 / 1.00 | 15/16 (94%, Wilson 72–99%) | 85 ms | compile fails ¹ | not measured (no NPU here) | `timm/vit_small_patch14_dinov2.lvd142m`, 85 MB on disk (265 MB fetched) |
| `dinomaly` | refused | 318 s (2 epochs, 448 px) | 54 s | not measured | not measured | 812 ms (448 px) | compile fails ¹ | not measured | DINOv2-base with registers, 346 MB |
| `efficient_ad` | not measured | — | — | — | — | — | — | — | ImageNette (≈1.5 GB, into `./datasets`) and teacher weights (into `./pre_trained`); stopped at 230 kB/s (≈1.8 h) |

¹ `[GPU] Could not find a suitable kernel for convert ... F16 → F32`: OpenVINO's GPU plugin on this NVIDIA card,
the same failure as the FP16 PatchCore IR (DECISIONS M0 #2). On the event laptop's Intel iGPU this is untested
(ONSITE_TODO).
² Verified: with an empty Hugging Face cache and no network, PatchCore training fails with
`LocalEntryNotFoundError`; with `HF_HOME` on `usb_payload/hf_home` it trains offline.

Why Dinomaly is refused: it needs inputs of at least 392 px (its crop size) and returns a 392×392 map, while our
crops, calibration, heatmaps and runtime use 256×256; and at 812 ms per crop on CPU it would double the cycle.
Why EfficientAd is not allowed yet: never trained here (see the download), so nothing is measured.

Weights for the allowed models are in `usb_payload/hf_home` (see RUNBOOK §0c).
To switch: set `inspection.model`, then `scripts/start.sh inspect all --view <view>` for each view, and check the
calibration and test numbers it prints against the table above.
