"""Load a recording and build reference signals from the phone's own sensors."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

STEP = 0.05       # seconds between grid points
SMOOTH = 1.0      # seconds of averaging, same for CAN and reference


@dataclass
class Recording:
    t: np.ndarray
    ids: np.ndarray
    data: np.ndarray          # (n, 8) bytes, short frames are padded with zeros
    sensors: dict

    def frames(self, can_id: int):
        m = self.ids == can_id
        return self.t[m], self.data[m]


def load(path) -> Recording:
    z = np.load(path)
    sensors = {k: z[k] for k in z.files if not k.startswith("can_")}
    return Recording(z["can_t"], z["can_id"], z["can_data"], sensors)


def grid(rec: Recording) -> np.ndarray:
    return np.arange(1.5, rec.t[-1] - 1.5, STEP)


def resample(t, x, g):
    """Put a signal on the common time grid and smooth it."""
    return uniform_filter1d(np.interp(g, t, x), int(SMOOTH / STEP))


def references(rec: Recording, g) -> dict:
    """What the car was doing, measured without using the car's own network.

    The phone axes are forward, right, down.
    """
    s = rec.sensors
    speed = resample(s["gps_t"], s["gps_speed"], g)
    yaw = resample(s["imu_t"], s["gyro"][:, 2], g)
    return {
        "speed": speed * 3.6,                                  # km/h
        "yaw_rate": np.degrees(yaw),                           # deg/s
        "accel_forward": resample(s["acc_t"], s["acc"][:, 0], g),   # m/s^2
        "accel_side": resample(s["acc_t"], s["acc"][:, 1], g),      # m/s^2
    }


UNITS = {"speed": "km/h", "yaw_rate": "deg/s", "accel_forward": "m/s^2",
         "accel_side": "m/s^2"}
