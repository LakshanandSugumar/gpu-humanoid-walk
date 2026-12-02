"""Plot a training run's learning curves:  python scripts/plot.py runs/<run>"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

run = Path(sys.argv[1])
rows = list(csv.DictReader(open(run / "log.csv")))
col = lambda k: np.array([float(r[k]) for r in rows])
x = col("env_steps") / 1e6
panels = [("reward_per_step", "reward / step"), ("ep_len", "episode length (steps)"),
          ("rew/vx", "forward speed (m/s)"), ("rew/track_lin", "velocity tracking (0-1)")]
fig, axs = plt.subplots(1, 4, figsize=(16, 3.4))
for ax, (k, t) in zip(axs, panels):
    y = col(k)
    ax.plot(x, y, color="#76b900", lw=1.6)
    ax.set_title(t); ax.set_xlabel("env steps (M)"); ax.grid(alpha=0.3)
fig.tight_layout()
out = run / "curves.png"
fig.savefig(out, dpi=130)
print(f"wrote {out}")
