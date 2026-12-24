"""Find checksum bytes from the bytes alone."""
import numpy as np


def frame_length(data) -> int:
    """Longest used length. The source file drops trailing zero bytes."""
    used = np.flatnonzero(data.any(axis=0))
    return int(used[-1]) + 1 if len(used) else 0


def _rules(data, can_id, n):
    x = data[:, : n - 1].astype(int)
    total = x.sum(axis=1)
    id_sum = (can_id >> 8) + (can_id & 0xFF)
    return {
        "xor": np.bitwise_xor.reduce(x, axis=1),
        "sum": total & 0xFF,
        "sum + id": (total + id_sum) & 0xFF,
        "sum + id + length": (total + id_sum + n) & 0xFF,
        "negative sum": (-total) & 0xFF,
    }


def find_checksum(data, can_id, min_frames=100, min_values=8):
    """Test simple checksum rules on the last byte. Returns the best rule or None.

    A byte that hardly ever changes would match by luck, so it is skipped.
    """
    n = frame_length(data)
    if n < 2 or len(data) < min_frames:
        return None
    last = data[:, n - 1].astype(int)
    if len(np.unique(last)) < min_values:
        return None
    scores = {name: float((v == last).mean()) for name, v in _rules(data, can_id, n).items()}
    rule = max(scores, key=scores.get)
    if scores[rule] < 0.999:
        return None
    return {"id": can_id, "byte": n - 1, "rule": rule, "match": scores[rule], "frames": len(data)}
