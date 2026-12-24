"""Blind part of the project: raw messages in, found signals out."""
import numpy as np

from .data import grid, references
from .integrity import find_checksum
from .signals import find_signals

TRAIN_SHARE = 2 / 3
STRONG, POSSIBLE = 0.9, 0.7


def level(field) -> str:
    """Judge by the weaker of the two scores. A sign change means the link was luck."""
    a, b = field["corr_train"], field["corr_test"]
    if a * b <= 0:
        return "rejected"
    weakest = min(abs(a), abs(b))
    return "strong" if weakest >= STRONG else "possible" if weakest >= POSSIBLE else "rejected"


def run(rec, refs=None, min_rate_hz=5.0):
    """Return (checksums, fields). Messages slower than min_rate_hz are only checksum-tested."""
    g = grid(rec)
    refs = references(rec, g) if refs is None else refs
    train = g < g[0] + TRAIN_SHARE * (g[-1] - g[0])
    seconds = rec.t[-1] - rec.t[0]
    checksums, fields = [], []
    for can_id in np.unique(rec.ids):
        t, data = rec.frames(can_id)
        check = find_checksum(data, int(can_id))
        if check:
            checksums.append(check)
            data = data.copy()
            data[:, check["byte"]] = 0        # a checksum copies its message, so hide it
        if len(data) / seconds < min_rate_hz:
            continue
        for f in find_signals(t, data, refs, g, train):
            fields.append({"id": int(can_id), **f, "level": level(f)})
    order = {"strong": 0, "possible": 1, "rejected": 2}
    fields.sort(key=lambda f: (order[f["level"]], f["reference"], -abs(f["corr_test"])))
    return checksums, fields


def false_alarms(rec, shifts):
    """Same search with the references moved in time, so no link should be left."""
    refs = references(rec, grid(rec))
    rows = []
    for share in shifts:
        moved = {k: np.roll(v, int(share * len(v))) for k, v in refs.items()}
        fields = run(rec, moved)[1]
        rows.append({"shift": share, **{lv: sum(f["level"] == lv for f in fields)
                                        for lv in ("strong", "possible")}})
    return rows
