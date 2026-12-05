#!/usr/bin/env bash
# =============================================================================
#  Intel Physical AI Challenge (Zurich, Dec 4-6 2026): one-shot setup
#  Target: Ubuntu 24.04 (x86_64). Run as your normal user (NOT root); it calls
#  sudo where needed. Safe to re-run: every step skips work already done.
#
#  Installs:
#    System    build tools, ffmpeg, git-lfs, USB/camera tools, GL/EGL libs
#    Tooling   uv (Python), Node.js 24, Docker Engine + Compose
#    Intel     GPU compute runtime (Level Zero/OpenCL) + NPU driver, only if
#              Intel AI hardware is detected (or forced with --intel-drivers)
#    Studio    Intel Physical AI Studio (native: backend + UI) with the MuJoCo
#              simulated SO-101 plugin, LeRobot 0.7, physicalai-train, OpenVINO
#    Repos     openvinotoolkit/physicalai (runtime, conveyor demo, tutorials)
#    Envs      envs/sim    lightweight MuJoCo SO-101 sim (no torch)
#              envs/vision Anomalib + OpenVINO + PyTorch for defect detection
#    Launchers bin/start-studio.sh, bin/start-sim.sh, bin/conveyor-demo.sh,
#              bin/verify.sh
#
#  Usage:
#    bash setup_hackathon.sh                 # auto-detect hardware
#    bash setup_hackathon.sh --hw cpu        # force cpu | xpu | cuda
#    bash setup_hackathon.sh --no-docker     # skip Docker
#    bash setup_hackathon.sh --pull-docker-images   # also pull Studio images (~10+ GB)
#    bash setup_hackathon.sh --no-intel-drivers     # never touch GPU/NPU drivers
#    bash setup_hackathon.sh --intel-drivers        # force Intel driver install
#    WORKDIR=~/elsewhere bash setup_hackathon.sh    # change install folder
# =============================================================================
set -Eeuo pipefail

# ---------- settings ----------------------------------------------------------
WORKDIR="${WORKDIR:-$HOME/physical-ai-hackathon}"
STUDIO_REPO="https://github.com/open-edge-platform/physical-ai-studio.git"
STUDIO_REF="${STUDIO_REF:-main}"
RUNTIME_REPO="https://github.com/openvinotoolkit/physicalai.git"
# Matches the physicalai-mujoco-plugin version Studio pins (~=0.5.0)
RUNTIME_REF="${RUNTIME_REF:-physicalai-mujoco-plugin-v0.5.0}"
# Tested-together pins for the standalone sim env. mjviser >= 0.0.15 pulls in
# mujoco-core 4.x, which overwrites mujoco 3.x's shared library and breaks
# `import mujoco`. These are the same versions Studio's lockfile uses.
SIM_PINS=("physicalai-mujoco-plugin~=0.5.0" "mjviser==0.0.14" "mujoco==3.17.0")
VISION_PKGS=("anomalib[openvino]~=2.7" "openvino>=2026.0" "opencv-python-headless" "jupyterlab" "matplotlib")

HW="auto"; WITH_DOCKER=1; PULL_IMAGES=0; INTEL_DRIVERS="auto"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hw) HW="$2"; shift 2 ;;
    --no-docker) WITH_DOCKER=0; shift ;;
    --pull-docker-images) PULL_IMAGES=1; shift ;;
    --no-intel-drivers) INTEL_DRIVERS=0; shift ;;
    --intel-drivers) INTEL_DRIVERS=1; shift ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (see --help)"; exit 1 ;;
  esac
done

# ---------- helpers -------------------------------------------------------------
mkdir -p "$WORKDIR/logs"
LOG="$WORKDIR/logs/setup-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

C_B=$'\e[1;34m'; C_G=$'\e[1;32m'; C_Y=$'\e[1;33m'; C_R=$'\e[1;31m'; C_0=$'\e[0m'
step() { echo; echo "${C_B}==> $*${C_0}"; }
ok()   { echo "${C_G}  ✓ $*${C_0}"; }
warn() { echo "${C_Y}  ! $*${C_0}"; WARNINGS+=("$*"); }
die()  { echo "${C_R}  ✗ $*${C_0}"; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }
WARNINGS=()
trap 'echo "${C_R}Setup failed at line $LINENO. Full log: $LOG${C_0}"' ERR

# ---------- 0. preflight --------------------------------------------------------
step "Preflight checks"
[[ $EUID -ne 0 ]] || die "Run as your normal user, not root (the script uses sudo itself)."
. /etc/os-release
[[ "${ID:-}" == "ubuntu" ]] || die "This script targets Ubuntu (found: ${ID:-unknown})."
[[ "${VERSION_ID:-}" == "24.04" ]] || warn "Tested on Ubuntu 24.04; you have ${VERSION_ID:-?}. Continuing."
[[ "$(uname -m)" == "x86_64" ]] || die "x86_64 required (found $(uname -m))."
FREE_GB=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc '0-9')
(( FREE_GB >= 30 )) || warn "Only ${FREE_GB} GB free in \$HOME; the full install needs ~25-30 GB."
sudo -v || die "sudo is required."
# keep sudo alive for the whole run
( while true; do sudo -n true; sleep 50; kill -0 "$$" 2>/dev/null || exit; done ) 2>/dev/null &
ok "Ubuntu ${VERSION_ID}, $(uname -r), ${FREE_GB} GB free, logging to $LOG"

# ---------- 1. system packages --------------------------------------------------
step "System packages (apt)"
sudo apt-get update -y
sudo apt-get install -y \
  build-essential g++ pkg-config cmake git git-lfs curl wget ca-certificates gnupg \
  software-properties-common pciutils usbutils v4l-utils ffmpeg \
  libgl1 libegl1 libgles2 libosmesa6 libglib2.0-0 libusb-1.0-0 libusb-1.0-0-dev \
  libclang-dev python3-venv unzip jq
git lfs install --skip-repo >/dev/null
ok "System packages installed"

# ---------- 2. hardware detection -----------------------------------------------
step "Hardware detection"
HAS_NVIDIA=0; HAS_INTEL_GPU=0; HAS_INTEL_NPU=0; IS_CORE_ULTRA=0
if have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; then HAS_NVIDIA=1; fi
if lspci -nn | grep -iE 'VGA|Display|3D' | grep -qi 'Intel'; then HAS_INTEL_GPU=1; fi
if lspci -nn | grep -i 'Processing accelerators' | grep -qi 'Intel' \
   || [[ -e /dev/accel/accel0 ]] || lsmod | grep -q '^intel_vpu'; then HAS_INTEL_NPU=1; fi
grep -q 'Core(TM) Ultra' /proc/cpuinfo && IS_CORE_ULTRA=1 || true
CPU_NAME=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs)
echo "  CPU: $CPU_NAME"
echo "  NVIDIA GPU: $HAS_NVIDIA | Intel GPU: $HAS_INTEL_GPU | Intel NPU: $HAS_INTEL_NPU | Core Ultra: $IS_CORE_ULTRA"

if [[ "$HW" == "auto" ]]; then
  if (( HAS_NVIDIA )); then HW=cuda
  elif (( IS_CORE_ULTRA )); then HW=xpu   # Core Ultra iGPUs are PyTorch-XPU capable
  else HW=cpu; fi
fi
[[ "$HW" =~ ^(cpu|xpu|cuda)$ ]] || die "--hw must be cpu, xpu or cuda"
ok "PyTorch backend: $HW  (override with --hw)"

case "$HW" in
  cpu)  TORCH_INDEX="https://download.pytorch.org/whl/cpu" ;;
  xpu)  TORCH_INDEX="https://download.pytorch.org/whl/xpu" ;;
  cuda) TORCH_INDEX="" ;;   # PyPI default wheels are CUDA builds
esac

# ---------- 3. user groups (serial ports, cameras, GPU/NPU) ---------------------
step "User groups"
for g in dialout video plugdev render; do
  getent group "$g" >/dev/null || sudo groupadd "$g"
  if id -nG "$USER" | tr ' ' '\n' | grep -qx "$g"; then ok "already in $g"
  else sudo usermod -aG "$g" "$USER"; ok "added to $g (takes effect after logout/login)"; NEED_RELOGIN=1; fi
done

# ---------- 4. uv ---------------------------------------------------------------
step "uv (Python package manager)"
export PATH="$HOME/.local/bin:$PATH"
if ! have uv; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"
uv self update >/dev/null 2>&1 || true
ok "$(uv --version)"

# ---------- 5. Node.js 24 (Studio UI) --------------------------------------------
step "Node.js 24"
node_major() { node -v 2>/dev/null | sed -E 's/^v([0-9]+).*/\1/' || echo 0; }
if [[ "$(node_major)" -lt 24 ]]; then
  if [[ -s "$HOME/.nvm/nvm.sh" ]]; then
    # An nvm-managed node would shadow a system install, so upgrade through nvm.
    set +u; . "$HOME/.nvm/nvm.sh"; nvm install 24; nvm alias default 24; nvm use 24; set -u
  else
    curl -fsSL https://deb.nodesource.com/setup_24.x | sudo -E bash -
    sudo apt-get install -y nodejs
  fi
  hash -r
fi
[[ "$(node_major)" -ge 24 ]] || die "Node 24 needed but '$(command -v node)' is $(node -v). Run: which -a node"
ok "node $(node -v), npm $(npm -v) at $(command -v node)"

# ---------- 6. Docker -------------------------------------------------------------
if (( WITH_DOCKER )); then
  step "Docker Engine + Compose"
  if ! have docker; then
    sudo install -m 0755 -d /etc/apt/keyrings
    sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    sudo chmod a+r /etc/apt/keyrings/docker.asc
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
      | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
    sudo apt-get update -y
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  fi
  sudo systemctl enable --now docker >/dev/null 2>&1 || true
  if ! id -nG "$USER" | tr ' ' '\n' | grep -qx docker; then sudo usermod -aG docker "$USER"; NEED_RELOGIN=1; fi
  ok "$(sudo docker --version); $(sudo docker compose version)"
else
  step "Docker skipped (--no-docker)"
fi

# ---------- 7. Intel GPU + NPU drivers ------------------------------------------
want_intel=0
if [[ "$INTEL_DRIVERS" == "1" ]]; then want_intel=1
elif [[ "$INTEL_DRIVERS" == "auto" ]] && (( HAS_INTEL_NPU || IS_CORE_ULTRA )); then want_intel=1; fi

if (( want_intel )); then
  step "Intel GPU compute runtime (kobuk-team/intel-graphics PPA)"
  KVER=$(uname -r | cut -d- -f1); KMAJ=${KVER%%.*}; KMIN=$(echo "$KVER" | cut -d. -f2)
  if (( KMAJ < 6 || (KMAJ == 6 && KMIN < 17) )); then
    warn "Kernel $KVER is older than the 6.17 HWE kernel Intel validates Panther Lake on. Consider: sudo apt install linux-generic-hwe-24.04 && reboot"
  fi
  sudo add-apt-repository -y ppa:kobuk-team/intel-graphics
  sudo apt-get update -y
  sudo apt-get install -y libze-intel-gpu1 libze1 intel-metrics-discovery intel-opencl-icd clinfo intel-gsc \
    intel-media-va-driver-non-free libvpl2 vainfo || warn "Some Intel GPU packages failed to install; see log."
  ok "Intel GPU runtime installed"

  if (( HAS_INTEL_NPU )) || [[ "$INTEL_DRIVERS" == "1" ]]; then
    step "Intel NPU driver (latest GitHub release, Ubuntu 24.04 build)"
    NPU_TMP=$(mktemp -d)
    NPU_URL=$(curl -fsSL https://api.github.com/repos/intel/linux-npu-driver/releases/latest \
      | jq -r '.assets[].browser_download_url | select(test("ubuntu2404\\.tar\\.gz$"))' | head -1)
    if [[ -n "$NPU_URL" ]]; then
      echo "  downloading $NPU_URL"
      curl -fsSL "$NPU_URL" -o "$NPU_TMP/npu.tar.gz"
      tar -xf "$NPU_TMP/npu.tar.gz" -C "$NPU_TMP"
      ( cd "$NPU_TMP" && sudo apt-get install -y ./intel-*.deb ) || warn "NPU driver install failed; see log."
      ok "NPU driver installed (reboot before first use)"
      NEED_REBOOT=1
    else
      warn "Could not find an Ubuntu 24.04 NPU driver asset; install manually from github.com/intel/linux-npu-driver/releases"
    fi
    rm -rf "$NPU_TMP"
  fi
else
  step "Intel drivers skipped (no Core Ultra / NPU detected, or --no-intel-drivers)"
fi

# ---------- 8. repositories -------------------------------------------------------
step "Repositories in $WORKDIR"
cd "$WORKDIR"
if [[ ! -d physical-ai-studio/.git ]]; then
  git clone --branch "$STUDIO_REF" "$STUDIO_REPO" physical-ai-studio
else
  git -C physical-ai-studio fetch --all -q && git -C physical-ai-studio checkout -q "$STUDIO_REF" \
    && git -C physical-ai-studio pull -q --ff-only || warn "Could not update physical-ai-studio (local changes?)"
fi
ok "physical-ai-studio @ $(git -C physical-ai-studio rev-parse --short HEAD)"

if [[ ! -d physicalai/.git ]]; then
  git clone "$RUNTIME_REPO" physicalai
fi
git -C physicalai fetch --tags -q || true
git -C physicalai checkout -q "$RUNTIME_REF"
git -C physicalai lfs pull || warn "git lfs pull failed for physicalai (robot meshes); retry later"
ok "physicalai @ $RUNTIME_REF"

# ---------- 9. Studio backend (native) -------------------------------------------
step "Physical AI Studio backend: uv sync --extra $HW --extra mujoco (large download)"
cd "$WORKDIR/physical-ai-studio/application/backend"
[[ -f .env ]] || cp .env.example .env
# Always pass the same extras: a bare `uv run`/`uv sync` here would re-sync
# WITHOUT them and uninstall torch and the MuJoCo plugin.
uv sync --extra "$HW" --extra mujoco
ok "Studio backend env ready"

step "Prefetching MuJoCo Menagerie robot models"
uv run --extra "$HW" --extra mujoco physicalai-mujoco prefetch \
  || warn "Model prefetch failed; it will retry on first sim start"

# ---------- 10. Studio UI ----------------------------------------------------------
step "Physical AI Studio UI (npm install)"
cd "$WORKDIR/physical-ai-studio/application/ui"
npm install --no-audit --no-fund
ok "Studio UI dependencies installed"

# ---------- 11. Studio Docker config (the hackathon's recommended path) ---------
if (( WITH_DOCKER )); then
  step "Studio Docker configuration"
  cd "$WORKDIR/physical-ai-studio/application/docker"
  [[ -f .env ]] || cp .env.example .env
  sed -i "s/^COMPOSE_PROFILES=.*/COMPOSE_PROFILES=$HW/" .env
  sed -i "s/^# APP_UID=.*/APP_UID=$(id -u)/; s/^# APP_GID=.*/APP_GID=$(id -g)/" .env
  bash ./setup-devices.sh "--$HW" || warn "setup-devices.sh reported a problem; see log."
  if (( PULL_IMAGES )); then sudo docker compose pull || warn "Docker image pull failed"; fi
  ok "Docker profile set to $HW"
fi

# ---------- 12. standalone envs -------------------------------------------------
step "envs/sim: lightweight MuJoCo SO-101 simulation (Python 3.12)"
mkdir -p "$WORKDIR/envs"; cd "$WORKDIR/envs"
[[ -d sim ]] || uv venv -q -p 3.12 sim
uv pip install -q -p sim/bin/python "${SIM_PINS[@]}"
ok "sim env ready"

step "envs/vision: Anomalib + OpenVINO + PyTorch ($HW)"
[[ -d vision ]] || uv venv -q -p 3.12 vision
if [[ -n "$TORCH_INDEX" ]]; then
  uv pip install -q -p vision/bin/python torch torchvision --index-url "$TORCH_INDEX"
fi
uv pip install -q -p vision/bin/python "${VISION_PKGS[@]}"
ok "vision env ready"

step "Pre-downloading pretrained backbones (so venue Wi-Fi doesn't matter)"
# Anomalib's PaDiM/PatchCore pull these from the Hugging Face Hub on first use.
vision/bin/python - <<'PY' || warn "Backbone prefetch failed; they will download on first training run"
import timm
for name in ["resnet18", "wide_resnet50_2"]:
    timm.create_model(name, pretrained=True, features_only=True)
    print(f"   cached {name}")
PY

# ---------- 13. launcher scripts -------------------------------------------------
step "Launcher scripts in $WORKDIR/bin"
mkdir -p "$WORKDIR/bin"
cat > "$WORKDIR/bin/start-studio.sh" <<EOF
#!/usr/bin/env bash
# Starts Studio natively: backend on :7860, UI on :3000. Ctrl+C stops both.
set -e
export PATH="\$HOME/.local/bin:\$PATH"
cd "$WORKDIR/physical-ai-studio/application/backend"
uv run --extra $HW --extra mujoco physicalai-studio serve &
BACK=\$!
trap 'kill \$BACK 2>/dev/null' EXIT
cd "$WORKDIR/physical-ai-studio/application/ui"
echo "Studio UI -> http://localhost:3000   (backend http://localhost:7860)"
npm run start
EOF

cat > "$WORKDIR/bin/start-sim.sh" <<EOF
#!/usr/bin/env bash
# Simulated SO-101 for Studio. Default scene: conveyor_sort (cracked items -> REJECT bin).
# Viewer: http://127.0.0.1:9090   Cameras: http://127.0.0.1:8080/cameras/{wrist,overview}/mjpeg
# Other scenes: single_pick_place, yahtzee.  Usage: start-sim.sh [scene] [extra args]
export PATH="\$HOME/.local/bin:\$PATH"
SCENE="\${1:-conveyor_sort}"; shift || true
cd "$WORKDIR/physical-ai-studio/application/backend"
exec uv run --extra $HW --extra mujoco physicalai-mujoco start --profile so101 --scene "\$SCENE" "\$@"
EOF

cat > "$WORKDIR/bin/conveyor-demo.sh" <<EOF
#!/usr/bin/env bash
# Intel's scripted demonstrator sorting the conveyor (headless) and writing a video.
# Usage: conveyor-demo.sh [belt_speed_m_per_s] [episodes]
SPEED="\${1:-0.03}"; EPIS="\${2:-1}"
OUT="$WORKDIR/logs/conveyor-demo-\$(date +%H%M%S).mp4"
cd "$WORKDIR/physicalai/packages/physicalai-mujoco-plugin"
[[ -n "\${DISPLAY:-}\${WAYLAND_DISPLAY:-}" ]] || export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
"$WORKDIR/envs/sim/bin/python" scripts/run_conveyor_demo.py --speed "\$SPEED" --episodes "\$EPIS" --video "\$OUT"
echo "Video: \$OUT"
EOF

VERIFY_SRC=$(ls -t "$(dirname "$(readlink -f "$0")")"/verify_hackathon*.sh 2>/dev/null | head -1 || true)
if [[ -n "$VERIFY_SRC" ]]; then cp "$VERIFY_SRC" "$WORKDIR/bin/verify.sh"
else warn "verify_hackathon.sh not found next to this script; copy it to $WORKDIR/bin/verify.sh"; fi
sed -i "s|^WORKDIR=.*|WORKDIR=\"\${WORKDIR:-$WORKDIR}\"|; s|^HW=.*|HW=\"\${HW:-$HW}\"|" "$WORKDIR/bin/verify.sh" 2>/dev/null || true
chmod +x "$WORKDIR"/bin/*.sh
ok "bin/start-studio.sh  bin/start-sim.sh  bin/conveyor-demo.sh  bin/verify.sh"

# ---------- done ------------------------------------------------------------------
step "Setup finished"
echo "  Workspace:  $WORKDIR"
echo "  Backend:    $HW"
echo "  Log:        $LOG"
if (( ${#WARNINGS[@]} )); then
  echo "${C_Y}  Warnings:${C_0}"; for w in "${WARNINGS[@]}"; do echo "   - $w"; done
fi
echo
if [[ -n "${NEED_REBOOT:-}" ]]; then
  echo "${C_Y}  REBOOT now (NPU driver + new groups), then run: $WORKDIR/bin/verify.sh${C_0}"
elif [[ -n "${NEED_RELOGIN:-}" ]]; then
  echo "${C_Y}  LOG OUT and back in (new groups: dialout/video/render/docker), then run: $WORKDIR/bin/verify.sh${C_0}"
else
  echo "  Next: $WORKDIR/bin/verify.sh"
fi
