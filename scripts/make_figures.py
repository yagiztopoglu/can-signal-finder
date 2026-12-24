"""Draw the README figures from the results folder."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from canfinder.data import UNITS, grid, load, references, resample
from canfinder.pipeline import TRAIN_SHARE
from canfinder.signals import decode, flip_rate

BLUE, GRAY, INK, MUTED = "#2a78d6", "#8a8984", "#1f1f1e", "#6b6a66"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#d5d4cf",
                     "axes.spines.top": False, "axes.spines.right": False})
TITLES = {"speed": "Speed", "yaw_rate": "Turning rate", "accel_forward": "Forward acceleration"}


def main():
    rec = load(ROOT / "data/rav4_60s.npz")
    g = grid(rec)
    refs = references(rec, g)
    tab = pd.read_csv(ROOT / "results/signals.csv")
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True)
    split = g[0] + TRAIN_SHARE * (g[-1] - g[0])
    for ax, (name, title) in zip(axes, TITLES.items()):
        best = tab[(tab.reference == name) & (tab.verdict == "correct")].sort_values(
            "rmse_test").iloc[0]
        t, d = rec.frames(best.id)
        v = resample(t - best.lag_s, decode(d, best.start, best.length, best.signed), g)
        ax.axvspan(split, g[-1], color="#f1f0ec", lw=0)
        ax.plot(g, refs[name], color=GRAY, lw=3, label="phone sensor")
        ax.plot(g, best.scale * v + best.offset, color=BLUE, lw=1.6, label="decoded from CAN bytes")
        ax.set_title(f"{title}: message {best.id}, bits {best.start}-{best.start + best.length - 1}",
                     loc="left", fontsize=11)
        ax.set_ylabel(UNITS[name])
        ax.grid(axis="y", color="#eceae5", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].text(split + 0.4, axes[0].get_ylim()[0] + 2, "not used for fitting", color=MUTED)
    axes[0].legend(frameon=False, ncols=2, loc="upper right", bbox_to_anchor=(1, 1.22))
    axes[-1].set_xlabel("time (s)")
    fig.align_ylabels()
    fig.tight_layout()
    fig.savefig(ROOT / "docs/decoded_signals.png", dpi=150)

    f = flip_rate(rec.frames(36)[1]).reshape(8, 8)
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    im = ax.pcolormesh(f, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", ["#f4f3ef", "#9ec5f4", "#1c5cab"]), edgecolors="white", lw=2)
    ax.invert_yaxis()
    ax.set_xticks([i + .5 for i in range(8)], range(8))
    ax.set_yticks([i + .5 for i in range(8)], [f"byte {i}" for i in range(8)])
    ax.tick_params(length=0)
    ax.set_xlabel("bit in the byte")
    for s in ax.spines.values():
        s.set_visible(False)
    for row, text in ((1, "turning rate"), (3, "forward acceleration"), (5, "side acceleration"),
                      (7, "checksum")):
        ax.text(8.15, row + (0 if row < 7 else .5), text, va="center", color=INK)
    ax.set_title("How often each bit changes in message 36", loc="left", fontsize=11)
    fig.colorbar(im, ax=ax, pad=0.27, shrink=0.8, label="share of frames")
    fig.tight_layout()
    fig.savefig(ROOT / "docs/bit_map.png", dpi=150)


if __name__ == "__main__":
    main()
