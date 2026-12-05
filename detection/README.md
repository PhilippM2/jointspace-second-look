# Defect detection: Anomalib 2.7 + OpenVINO, 3 cameras

One anomaly model per camera (two fixed external cameras + SO-101 wrist camera at a fixed pose),
fused into one decision: **defect if any camera exceeds its threshold**. The result is the
structured signal (label, scores, regions, heatmaps) for the policy.

```
camera frames ──► ROI crop ──► OpenVINO model per camera (CPU/GPU/NPU) ──► fusion ──► DetectionResult
   ext_left                     weights/anomaly/ext_left/model.xml                     label, scores,
   ext_right                    weights/anomaly/ext_right/model.xml                    bbox/peak, heatmaps,
   wrist                        weights/anomaly/wrist/model.xml                        latency per stage
```

| File | Purpose |
|---|---|
| `configs/anomaly_detection.yaml` | cameras, ROIs, exposure lock, training, thresholds, devices |
| `detection/cameras.py` | camera interface: `opencv`, `realsense`, `replay`, `mock` |
| `detection/capture.py` | live preview of all cameras, `g`/`d` saves a synchronized set |
| `detection/train.py` | Folder datamodule → PaDiM/PatchCore → OpenVINO IR (static 1×3×256×256) |
| `detection/detector.py` | `MultiCamDetector` library (use this from `pipeline/`) |
| `detection/infer.py` | live / one-shot / offline inference CLI |
| `benchmarks/anomaly_latency.py` | latency per camera model × device → CSV |

## Setup (own venv, not the Physical AI Studio one)

Windows (Surface):
```powershell
py -3.12 -m venv .venv-anomaly
.venv-anomaly\Scripts\activate
pip install -r requirements-anomaly.txt
pip uninstall -y opencv-python-headless opencv-python; pip install opencv-python
```
Ubuntu (Intel laptop):
```bash
python3 -m venv .venv-anomaly && source .venv-anomaly/bin/activate
pip install -r requirements-anomaly.txt
pip uninstall -y opencv-python-headless opencv-python && pip install opencv-python
python -c "import openvino as ov; print(ov.Core().available_devices)"   # expect CPU, GPU, NPU
```
Anomalib pulls the headless OpenCV build (no windows), hence the swap. The first training run
downloads the pretrained backbone from the Hugging Face hub (needs internet once).

## Workflow

**1. Set up cameras.** Put the camera indices into `configs/anomaly_detection.yaml`
(`source: 0/1/2`). On Windows the RealSense RGB stream usually shows up as a normal webcam; if
OpenCV picks the wrong node, use `backend: realsense` with the serial number (needs `pyrealsense2`).

**2. Capture.** Move the arm to the fixed inspection pose, then:
```bash
python -m detection.capture                 # all cameras
python -m detection.capture --mock          # test without hardware
```
- First press `1`/`2`/`3` + `r` per camera to draw the ROI around the taped spot and paste the
  printed `roi: [...]` line into the config (restart capture so it saves crops).
- `g` = good set, `d` = defect set. Aim for **≥30 good** per camera (vary brick position slightly
  and the lighting you expect at the demo); 5–15 defects are enough for threshold/metrics.
- Saved to `data/anomaly/<cam>/{good,defect}/` (ROI crop) and `data/anomaly/<cam>/raw/` (full
  frame). All cameras of one set share the file name. Data is git-ignored.

**3. Train + export** (PaDiM default: seconds on CPU; PatchCore: usually more accurate, slower):
```bash
python -m detection.train
python -m detection.train --cameras wrist --model patchcore
```
Writes `weights/anomaly/<cam>/model.xml/.bin` + `metadata.json` (AUROC/F1 if defects exist).
Without defect images, Anomalib's synthetic anomalies are used for validation. Copy the `weights/`
folder to the Intel laptop (USB/scp); it is git-ignored on purpose.

**4. Inference.**
```bash
python -m detection.infer                       # live, SPACE = detect, s = save image, q = quit
python -m detection.infer --device NPU          # all models on NPU
python -m detection.infer --once                # one JSON line, then exit
python -m detection.infer --images data/anomaly # offline check on captured sets
python -m detection.infer --mock                # mock cameras + mock models, no hardware
```
Per-camera devices: `inference.devices: {wrist: NPU, ext_left: GPU}`. Unavailable devices
fall back to CPU with a warning. Thresholds live in `inference.thresholds` (Anomalib's normalized
score, 0.5 = learned threshold). Lower a camera's threshold if it misses defects, raise it on false
alarms.

From the closed loop (`pipeline/`):
```python
from detection.config import load_config
from detection.detector import MultiCamDetector

det = MultiCamDetector(load_config())
res = det.detect({"ext_left": f1, "ext_right": f2, "wrist": f3})   # BGR frames
res.label           # "good" | "defect"  -> blue / pink plate
res.to_dict()       # scores, thresholds, per-camera bbox/peak (full-frame px), latency per stage
res.features()      # [is_defect, fused_score, score_ext_left, score_ext_right, score_wrist]
res.heatmaps        # {cam: HxW float 0..1}
```

**5. Benchmark** (run on the Intel laptop, results go to the judges):
```bash
python -m benchmarks.anomaly_latency                         # CPU, GPU, NPU from config
python -m benchmarks.anomaly_latency --devices NPU --iterations 300
```
Appends to `benchmarks/results/anomaly_latency.csv`: compile time, first inference,
pre/infer/e2e mean, p50/p95/p99, FPS, device name, OpenVINO version. `detection.infer --log-csv
benchmarks/results/infer_latency.csv` logs live per-camera latencies.

## Tips
- Exposure / white balance / focus are locked from the config at camera open; the log shows which
  settings the driver accepted (`NOT supported` = driver ignores it). Keep the scene lighting fixed.
- Retrain after moving a camera or changing the ROI.
- `training.compression: INT8_PTQ` gives smaller/faster models (uses training images for
  calibration); compare accuracy before using it in the demo.
- Exported models are static `[1,3,256,256]`, which the NPU needs. A first NPU compile can take a
  few seconds; `weights/anomaly/ov_cache/` makes later starts fast.
