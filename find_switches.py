"""Find on/off signals (brake, gas, turn signals) in the second recording.

python find_switches.py          (uses the same download as second_car.py)

The search only uses speed and turning rate that were decoded earlier in this project.
The reference file is opened at the end, to name what was found.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from canfinder.evaluate import read_dbc
from canfinder.signals import decode
from canfinder.switches import find_deceleration_switches, find_turn_signals, hold
from second_car import second_recording

HERE = Path(__file__).parent
STEP = 0.05


def motion(rec, g):
    """Speed in km/h, change of speed in m/s^2 and turning rate in deg/s (left is positive)."""
    t, d = rec.frames(180)
    speed = np.interp(g, t, decode(d, 40, 16, False) * 0.01)
    change = np.gradient(uniform_filter1d(speed, 20) / 3.6, STEP)
    t, d = rec.frames(36)
    yaw = uniform_filter1d(np.interp(g, t, decode(d, 6, 10, False) * 0.226), 20)
    return speed, change, yaw - np.median(yaw[speed < 0.1])


def names(dbc, can_id, start, length=1):
    return sorted({s["name"] for s in dbc.get(can_id, {}).get("signals", [])
                   if s["start"] < start + length and start < s["start"] + s["length"]})


def figure(g, speed, yaw, brake, field, state):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#d5d4cf", "xtick.color": "#6b6a66",
                         "ytick.color": "#6b6a66"})
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True)
    axes[0].fill_between(g, 0, 80, where=brake, color="#9ec5f4", lw=0, label="brake bit is on")
    axes[0].plot(g, speed, color="#1f1f1e", lw=1.6, label="speed")
    axes[0].set_ylabel("km/h")
    axes[0].set_title("Brake pedal: speed falls when the bit is on", loc="left", fontsize=11, pad=22)
    axes[1].fill_between(g, 0, 30, where=state == field["left"], color="#9ec5f4", lw=0,
                         label="left signal on")
    axes[1].fill_between(g, -30, 0, where=state == field["right"], color="#f5c08a", lw=0,
                         label="right signal on")
    axes[1].plot(g, np.where(speed > 1, yaw, 0), color="#1f1f1e", lw=1.2, label="turning rate")
    axes[1].set_ylabel("deg/s  (left is up)")
    axes[1].set_xlabel("time (s)")
    axes[1].set_title("Turn signals: the car turns to the side that was signalled", loc="left",
                      fontsize=11, pad=22)
    for ax in axes:
        ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(-0.01, 0.98), fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "docs/switches.png", dpi=150)


def main():
    rec = second_recording()
    g = np.arange(2, rec.t[-1] - 2, STEP)
    speed, change, yaw = motion(rec, g)
    pedals = find_deceleration_switches(rec, g, change, speed > 5)
    signals = find_turn_signals(rec, g, yaw, speed > 1)
    signals.sort(key=lambda f: -len(f["turns"]))

    control = []                      # same search with the motion moved in time
    for share in np.linspace(0.1, 0.9, 17):
        k = int(share * len(g))
        fake = find_turn_signals(rec, g, np.roll(yaw, k), np.roll(speed > 1, k))
        control.append({"shift": round(float(share), 2),
                        "pedal_groups": len(find_deceleration_switches(
                            rec, g, np.roll(change, k), np.roll(speed > 5, k))),
                        "turn_fields": len(fake),
                        "most_turns_explained": max((len(f["turns"]) for f in fake), default=0)})

    dbc = read_dbc(HERE / "data/reference/toyota_rav4_2017.dbc",
                   HERE / "data/reference/toyota_2017_full.dbc")
    rows = [{"group": k, "id": h["id"], "bit": h["bit"], "inverted": h["inverted"],
             "first_half": round(h["first_half"], 3), "second_half": round(h["second_half"], 3),
             "on_while_moving": round(float(h["state"][speed > 5].mean()), 3),
             "reference_name": " / ".join(names(dbc, h["id"], h["bit"]))}
            for k, group in enumerate(pedals, 1) for h in group]
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "results/switches.csv", index=False)
    pd.DataFrame(control).to_csv(HERE / "results/switches_control.csv", index=False)

    named = {n: h for grp in pedals for h in grp for n in names(dbc, h["id"], h["bit"])}
    brake, idle = named["BRAKE_PRESSED"]["state"], named["IDL1"]["state"]
    summary = {
        "pedal_groups": len(pedals),
        "brake_group": int(table[table.reference_name == "BRAKE_PRESSED"].group.iloc[0]),
        "gas_released_group": int(table[table.reference_name == "IDL1"].group.iloc[0]),
        "brake_and_gas_together_share": round(float((brake & ~idle).mean()), 4),
        "turn_signal_fields": [{**{k: v for k, v in f.items() if k != "turns"},
                                "turns": [[round(s, 1), side] for s, side in f["turns"]],
                                "reference_name": names(dbc, f["id"], f["start"], 2)} for f in signals],
        "control_runs": len(control),
        "control_pedal_groups": sum(c["pedal_groups"] for c in control),
        "control_runs_with_turn_fields": sum(c["turn_fields"] > 0 for c in control),
        "control_most_turns_explained": max(c["most_turns_explained"] for c in control),
    }
    (HERE / "results/switches.json").write_text(json.dumps(summary, indent=2))
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2))

    best = signals[0]
    t, d = rec.frames(best["id"])
    figure(g, speed, yaw, brake, best, hold(t, decode(d, best["start"], 2, False), g))


if __name__ == "__main__":
    main()
