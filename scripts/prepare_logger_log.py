"""Convert the sample log of brent-stone/CAN_Reverse_Engineering to our .npz format.

Usage: python scripts/prepare_logger_log.py <loggerProgram0.log> <output.npz>

The log is GPL-3 licensed, so it is not stored in this repository.
It has no phone sensors, only CAN messages.
"""
import sys

import numpy as np


def main(log: str, out: str) -> None:
    t, ids, data = [], [], []
    for line in open(log, encoding="utf-8", errors="ignore"):
        p = line.split()
        try:
            stamp, can_id, n = float(p[0].rstrip(":")), int(p[1], 16), int(p[2])
            row = [int(x, 16) for x in p[3:3 + n]]
        except (ValueError, IndexError):
            continue                                  # header lines
        if n > 8 or len(row) != n or can_id in (0x580, 0x581, 0x582):
            continue
        t.append(stamp), ids.append(can_id), data.append(row + [0] * (8 - n))
    t = np.array(t)
    order = np.argsort(t, kind="stable")
    np.savez_compressed(out, can_t=t[order] - t.min(), can_id=np.array(ids, np.int32)[order],
                        can_data=np.array(data, np.uint8)[order])
    print(f"{len(t)} messages, {len(set(ids))} IDs, {np.ptp(t):.0f} seconds -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
