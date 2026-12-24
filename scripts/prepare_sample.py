"""Turn one comma2k19 segment into the small .npz file this project uses.

Usage: python scripts/prepare_sample.py <segment folder> <output.npz>

Location (latitude/longitude) and the messages that carry the car's VIN are
left out on purpose: the project does not need them.
"""
import sys
from pathlib import Path

import numpy as np

VIN_IDS = (1408, 1409, 1410)


def main(segment: str, out: str) -> None:
    root = Path(segment) / "processed_log"
    load = lambda p: np.load(root / p)
    t = load("CAN/raw_can/t")
    address, bus = load("CAN/raw_can/address"), load("CAN/raw_can/src")
    payload = np.frombuffer(load("CAN/raw_can/data").tobytes(), np.uint8).reshape(-1, 8)
    keep = (bus == 0) & ~np.isin(address, VIN_IDS)
    t0 = t[0]
    gps = load("GNSS/live_gnss_ublox/value")
    np.savez_compressed(
        out,
        can_t=(t[keep] - t0), can_id=address[keep].astype(np.int32), can_data=payload[keep],
        gps_t=load("GNSS/live_gnss_ublox/t") - t0, gps_speed=gps[:, 2],
        imu_t=load("IMU/gyro/t") - t0, gyro=load("IMU/gyro/value"),
        acc_t=load("IMU/accelerometer/t") - t0, acc=load("IMU/accelerometer/value"),
    )
    print(f"{keep.sum()} messages, {len(np.unique(address[keep]))} IDs -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
