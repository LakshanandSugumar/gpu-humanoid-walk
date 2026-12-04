#!/usr/bin/env bash
# The extra G14 runs, one after another (start inside tmux):
#   run2: 3x longer (300M steps) with stronger, more frequent pushes
#   run3: repeat of the 100M baseline with a different seed
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
python scripts/train.py --preset gpu-small --total-steps 3e8 --push-vel 1.0 --push-interval 150 \
  --out runs/gpu2_robust 2>&1 | tee runs/gpu2_robust.log
python scripts/train.py --preset gpu-small --seed 1 --out runs/gpu3_seed1 2>&1 | tee runs/gpu3_seed1.log
