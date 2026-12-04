#!/usr/bin/env bash
# Set up an NVIDIA laptop (tested target: ASUS ROG Zephyrus G14) on Fedora for
# GPU training. Safe to re-run. Steps that need sudo are printed first.
#
#   bash scripts/setup_fedora.sh            # driver check + Python env
#   bash scripts/setup_fedora.sh --driver   # also install the NVIDIA driver
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${1:-}" == "--driver" ]]; then
  echo ">> Enabling RPM Fusion and installing the NVIDIA driver (akmod) ..."
  sudo dnf install -y \
    "https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm" \
    "https://mirrors.rpmfusion.org/nonfree/fedora/rpmfusion-nonfree-release-$(rpm -E %fedora).noarch.rpm"
  sudo dnf install -y akmod-nvidia xorg-x11-drv-nvidia-cuda
  if mokutil --sb-state 2>/dev/null | grep -q enabled; then
    echo ">> Secure Boot is on: enrolling the akmods signing key."
    echo "   Choose a one-time password now; on next boot pick 'Enroll MOK' and type it."
    sudo kmodgenca -a || true
    sudo mokutil --import /etc/pki/akmods/certs/public_key.der || true
  fi
  echo ">> Building the kernel module (can take ~5 min) ..."
  sudo akmods --force
  echo ">> Done. Reboot, then run this script again without --driver."
  exit 0
fi

# ---- 1. GPU visible?
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
  echo "!! nvidia-smi not working. Install the driver first:  bash scripts/setup_fedora.sh --driver"
  if command -v supergfxctl >/dev/null; then
    echo "   G14 note: GPU mode is '$(supergfxctl -g 2>/dev/null)'. It must be Hybrid (or AsusMuxDgpu), not Integrated:"
    echo "   supergfxctl -m Hybrid   (then log out / reboot)"
  fi
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# ---- 2. Python env with CUDA JAX (pip wheels bundle CUDA + cuDNN; no system toolkit needed)
PY=${PYTHON:-python3}
$PY -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -U "jax[cuda12]" "mujoco-mjx[warp]" optax imageio imageio-ffmpeg matplotlib pytest

# Some JAX ops (e.g. batched Cholesky) fail with "Error loading CUDA libraries"
# unless the pip-installed NVIDIA libs are on LD_LIBRARY_PATH. Add them once.
if ! grep -q "site-packages/nvidia" .venv/bin/activate; then
  cat >> .venv/bin/activate <<'ACT'

# CUDA libraries from the nvidia-* pip wheels
LD_LIBRARY_PATH="$(find "$VIRTUAL_ENV"/lib/python3*/site-packages/nvidia -type d -name lib | paste -sd:)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_LIBRARY_PATH
ACT
fi
deactivate
source .venv/bin/activate

python - <<'PY'
import jax, jax.numpy as jnp
print("JAX", jax.__version__, "backend:", jax.default_backend(), jax.devices())
assert jax.default_backend() == "gpu", "JAX does not see the GPU"
x = jnp.ones((4096, 4096)); print("matmul ok:", float((x @ x).sum()))
PY
echo ">> Ready. Next:  source .venv/bin/activate && python scripts/bench.py && python scripts/train.py"
