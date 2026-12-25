"""Do the rules found in the first car still work in a second car?

python second_car.py          (downloads a 15 MB open log on the first run)

The second log has no phone sensors, so the car's own signals are compared with each other:
wheel speeds with the speed message, and acceleration with the change in speed.
"""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from canfinder.data import load
from canfinder.integrity import find_checksum
from canfinder.transfer import agreement, values, widen

HERE = Path(__file__).parent
URL = ("https://raw.githubusercontent.com/brent-stone/CAN_Reverse_Engineering/master/"
       "loggerProgram0.log")
WHEELS = ["WHEEL_SPEED_FR", "WHEEL_SPEED_FL", "WHEEL_SPEED_RR", "WHEEL_SPEED_RL"]


def second_recording():
    folder = HERE / "data/external"
    folder.mkdir(parents=True, exist_ok=True)
    log, npz = folder / "loggerProgram0.log", folder / "second_car.npz"
    if not npz.exists():
        if not log.exists():
            print("Downloading the open log...")
            urllib.request.urlretrieve(URL, log)
        subprocess.run([sys.executable, HERE / "scripts/prepare_logger_log.py", log, npz], check=True)
    return load(npz)


def checksums(rec):
    found = (find_checksum(rec.frames(i)[1], int(i)) for i in np.unique(rec.ids))
    return {c["id"]: c["rule"] for c in found if c}


def main():
    car1, car2 = load(HERE / "data/rav4_60s.npz"), second_recording()
    g = np.arange(2, car2.t[-1] - 2, 0.05)
    on_grid = lambda can_id, x: np.interp(g, car2.frames(can_id)[0], x)
    smooth = lambda x: uniform_filter1d(x, 20)

    table = pd.read_csv(HERE / "results/signals.csv")
    table = table[(table.verdict == "correct") & (table.level != "rejected")].set_index("signal")
    field = lambda name: table.loc[name, ["id", "start", "length", "signed", "scale", "offset"]].to_dict()

    speed = on_grid(180, values(field("SPEED"), car2.frames(180)[1]))
    rows, plot = [], {}
    for name in WHEELS:
        f = field(name)
        data = car2.frames(170)[1]
        fixed = widen(f, car1.frames(170)[1], data)
        before, after = on_grid(170, values(f, data)), on_grid(170, values(fixed, data))
        rows.append({"signal": name, "bits_before": f["length"], "bits_after": fixed["length"],
                     "difference_before_kmh": agreement(before, speed)["mean_difference"],
                     "difference_after_kmh": agreement(after, speed)["mean_difference"],
                     "correlation_after": agreement(after, speed)["correlation"]})
        plot[name] = before, after

    # Message 186, bits 6-15: the field that no reference file explains.
    moving = speed > 5
    change = np.gradient(smooth(speed) / 3.6, 0.05)
    acc = {"id": 186, "start": 6, "length": 10, "signed": False, "scale": 1.0, "offset": 0.0}
    raw = lambda can_id, start: smooth(on_grid(can_id, values(
        {**acc, "start": start}, car2.frames(can_id)[1])))
    unknown, known = raw(186, 6), raw(36, 22)

    c1, c2 = checksums(car1), checksums(car2)
    summary = {
        "messages": len(car2.t), "seconds": round(float(car2.t[-1])), "ids": len(np.unique(car2.ids)),
        "ids_shared_with_first_car": len(set(car1.ids.tolist()) & set(car2.ids.tolist())),
        "checksums": {"found": len(c2), "same_rule": len(set(c2.values()) | set(c1.values())) == 1,
                      "also_in_first_car": len(set(c1) & set(c2))},
        "message_186": {"with_acceleration_in_message_36": round(float(np.corrcoef(unknown, known)[0, 1]), 3),
                        "with_change_in_speed": round(float(np.corrcoef(unknown[moving], change[moving])[0, 1]), 3)},
    }
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "results/second_car_wheels.csv", index=False)
    (HERE / "results/second_car.json").write_text(json.dumps(summary, indent=2))
    print(out.round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#d5d4cf", "xtick.color": "#6b6a66", "ytick.color": "#6b6a66"})
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, sharey=True)
    titles = ("Before: the 13 bits seen in the first car", "After: one more top bit added")
    for ax, y, title in zip(axes, plot["WHEEL_SPEED_RR"], titles):
        ax.plot(g, speed, color="#8a8984", lw=3, label="speed message (180)")
        ax.plot(g, y, color="#2a78d6", lw=1.3, label="rear right wheel (170)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("km/h")
        ax.grid(axis="y", color="#eceae5", lw=0.8)
    axes[0].legend(frameon=False, ncols=2, loc="lower right", bbox_to_anchor=(1, 1))
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(HERE / "docs/second_car.png", dpi=150)


if __name__ == "__main__":
    main()
