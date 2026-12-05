#!/usr/bin/env bash
# Checks everything setup_hackathon.sh installed and prints PASS / WARN / FAIL.
# Run after logging out and back in (or rebooting).
WORKDIR="${WORKDIR:-$HOME/physical-ai-hackathon}"
HW="${HW:-cpu}"
export PATH="$HOME/.local/bin:$PATH"

P=0; W=0; F=0
pass() { printf "\e[1;32m PASS\e[0m  %s\n" "$*"; P=$((P+1)); }
wrn()  { printf "\e[1;33m WARN\e[0m  %s\n" "$*"; W=$((W+1)); }
fail() { printf "\e[1;31m FAIL\e[0m  %s\n" "$*"; F=$((F+1)); }
chk()  { local name="$1"; shift; if out=$("$@" 2>&1); then pass "$name: $(echo "$out" | head -1)"; else fail "$name: $(echo "$out" | tail -1)"; fi; }

echo "== Tools"
chk "uv"      uv --version
chk "node"    node -v
chk "git-lfs" git lfs version
chk "ffmpeg"  bash -c "ffmpeg -version | head -1 | cut -d' ' -f1-3"
if command -v docker >/dev/null; then
  if docker info >/dev/null 2>&1; then pass "docker: $(docker --version | cut -d, -f1) (no sudo needed)"
  else wrn "docker installed but not usable without sudo: log out/in for the docker group"; fi
  docker compose version >/dev/null 2>&1 && pass "docker compose: $(docker compose version --short)" || wrn "docker compose not usable yet"
else wrn "docker not installed (--no-docker?)"; fi

echo "== Groups (needed for the SO-101 serial port, cameras, GPU/NPU)"
for g in dialout video plugdev render; do
  id -nG | tr ' ' '\n' | grep -qx "$g" && pass "in group $g" || fail "not in group $g (log out and back in)"
done

echo "== Devices (informational)"
ls /dev/ttyACM* /dev/ttyUSB* >/dev/null 2>&1 && pass "serial ports: $(ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null | xargs)" || wrn "no /dev/ttyACM* or /dev/ttyUSB* (fine until the arm is plugged in)"
ls /dev/video* >/dev/null 2>&1 && pass "cameras: $(ls /dev/video* | xargs)" || wrn "no /dev/video* cameras"
ls /dev/dri/renderD* >/dev/null 2>&1 && pass "GPU render node: $(ls /dev/dri/renderD* | xargs)" || wrn "no /dev/dri render node"
[[ -e /dev/accel/accel0 ]] && pass "Intel NPU device: /dev/accel/accel0" || wrn "no NPU device (/dev/accel/accel0); expected on non-Core-Ultra laptops"

STUDIO="$WORKDIR/physical-ai-studio/application/backend"
echo "== Studio environment ($STUDIO)"
if [[ -d "$STUDIO/.venv" ]]; then
  "$STUDIO/.venv/bin/python" - <<'PY' && pass "Studio imports OK" || fail "Studio env import test failed (see above)"
import importlib, sys
mods = ["torch", "lerobot", "physicalai", "physicalai.train", "physicalai.policies",
        "physicalai_so101_plugin", "physicalai_mujoco_plugin", "openvino", "cv2", "mujoco"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"   {m:28s} {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        bad.append(m); print(f"   {m:28s} ERROR {e}")
import torch
print(f"   torch.cuda available         {torch.cuda.is_available()}")
print(f"   torch.xpu  available         {hasattr(torch, 'xpu') and torch.xpu.is_available()}")
import openvino as ov
print(f"   OpenVINO devices             {ov.Core().available_devices}")
sys.exit(1 if bad else 0)
PY
else fail "Studio venv missing at $STUDIO/.venv"; fi

echo "== Simulation: load SO-101 conveyor_sort and render one camera frame"
SIMPY="$WORKDIR/envs/sim/bin/python"
if [[ -x "$SIMPY" ]]; then
  [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] || export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  "$SIMPY" - <<'PY' && pass "MuJoCo sim + rendering OK" || fail "sim test failed (try MUJOCO_GL=osmesa)"
import mujoco, numpy as np
from physicalai_mujoco_plugin.scene_registry import get_scene, get_reset_fn
model = get_scene("conveyor_sort").load_model()
data = mujoco.MjData(model)
get_reset_fn("conveyor_sort")(model, data, np.random.default_rng(0))
for _ in range(50):
    mujoco.mj_step(model, data)
cams = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
r = mujoco.Renderer(model, 480, 640)
r.update_scene(data, camera=cams[0] if cams else -1)
img = r.render()
print(f"   mujoco {mujoco.__version__} | bodies={model.nbody} joints={model.njnt} cameras={cams}")
print(f"   rendered {img.shape} from '{cams[0] if cams else 'free'}', mean pixel {img.mean():.1f}")
assert img.mean() > 1.0, "rendered frame is black"
PY
else fail "sim env missing at $WORKDIR/envs/sim"; fi

echo "== Vision environment (Anomalib + OpenVINO)"
VISPY="$WORKDIR/envs/vision/bin/python"
if [[ -x "$VISPY" ]]; then
  "$VISPY" - <<'PY' && pass "vision imports OK" || fail "vision env import test failed"
import anomalib, openvino as ov, torch, cv2
print(f"   anomalib {anomalib.__version__} | openvino {ov.__version__} | torch {torch.__version__} | cv2 {cv2.__version__}")
print(f"   OpenVINO devices {ov.Core().available_devices}")
PY
else fail "vision env missing at $WORKDIR/envs/vision"; fi

echo "== Intel drivers (informational)"
if command -v clinfo >/dev/null; then
  n=$(clinfo -l 2>/dev/null | grep -c "Device") ; [[ $n -gt 0 ]] && pass "OpenCL devices: $n" || wrn "clinfo finds no OpenCL device"
else wrn "clinfo not installed (Intel GPU runtime skipped, normal on non-Intel laptops)"; fi

echo
echo "Summary: $P passed, $W warnings, $F failed"
[[ $F -eq 0 ]]
