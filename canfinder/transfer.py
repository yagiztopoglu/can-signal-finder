"""Take fields found in one car and check them on another recording."""
import numpy as np

from .signals import decode, grow


def widen(field, old_data, new_data):
    """Add top bits that never moved in the old recording but do move in the new one.

    Those bits held a fixed value in the old recording, and that value was hidden in the
    offset. When the bits join the field, their share has to leave the offset.
    """
    start, length = field["start"], field["length"]
    end = start + length
    new_start, _ = grow(new_data, start, length)
    if new_start >= start:
        return dict(field)
    extra = decode(old_data, new_start, start - new_start, False)
    if (extra != extra[0]).any():
        return dict(field)
    hidden = int(extra[0]) << length
    return {**field, "start": new_start, "length": end - new_start,
            "offset": field["offset"] - hidden * field["scale"]}


def values(field, data):
    return field["scale"] * decode(data, field["start"], field["length"], field["signed"]) \
        + field["offset"]


def agreement(a, b):
    """Correlation and mean absolute difference of two signals on the same time grid."""
    return {"correlation": float(np.corrcoef(a, b)[0, 1]),
            "mean_difference": float(np.abs(a - b).mean())}
