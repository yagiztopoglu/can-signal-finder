"""Find on/off signals: brake pedal, gas pedal and turn signals.

A number follows speed smoothly, but a switch jumps between two states. So correlation is
the wrong tool here. This module asks simpler questions, such as "is the car slowing down
more when this bit is on?". Like signals.py, it never reads the DBC file.
"""
import numpy as np


def hold(t, x, g):
    """Value of the last message before each grid time. Switches must not be averaged."""
    return x[np.clip(np.searchsorted(t, g, side="right") - 1, 0, len(t) - 1)]


def switch_bits(data, min_changes=4, max_share=0.02):
    """Bits that change a few times but far less often than bits inside a number."""
    bits = np.unpackbits(data, axis=1)
    changes = (bits[1:] != bits[:-1]).sum(axis=0)
    return np.flatnonzero((changes >= min_changes) & (changes < max_share * len(data)))


def separation(on, x):
    """Chance that x is higher at a random "on" moment than at a random "off" moment.

    0.5 means the bit says nothing about x, 1.0 means a perfect split (this is the AUC).
    """
    n_on, n_off = int(on.sum()), int((~on).sum())
    if min(n_on, n_off) < 50:
        return 0.5
    rank = np.empty(len(x))
    rank[np.argsort(x, kind="stable")] = np.arange(len(x))
    return float((rank[on].sum() - n_on * (n_on - 1) / 2) / (n_on * n_off))


def find_deceleration_switches(rec, g, change, moving, min_score=0.9):
    """Bits whose state separates slowing down from the rest, in both halves of the drive.

    Bits with the same or the opposite state are put in one group.
    """
    first = g < g[len(g) // 2]
    hits = []
    for can_id in np.unique(rec.ids):
        t, data = rec.frames(can_id)
        if len(data) < 100:
            continue
        bits = np.unpackbits(data, axis=1).astype(bool)
        for b in switch_bits(data):
            on = hold(t, bits[:, b], g)
            scores = [separation(on[m], -change[m]) for m in (first & moving, ~first & moving)]
            inverted = scores[0] < 0.5
            if inverted:
                on, scores = ~on, [1 - s for s in scores]
            if min(scores) >= min_score:
                hits.append({"id": int(can_id), "bit": int(b), "inverted": inverted,
                             "first_half": scores[0], "second_half": scores[1], "state": on})
    hits.sort(key=lambda h: -min(h["first_half"], h["second_half"]))
    groups = []
    for h in hits:
        for group in groups:
            if (group[0]["state"] == h["state"]).mean() >= 0.99:
                group.append(h)
                break
        else:
            groups.append([h])
    return groups


def _episodes(state, value, g):
    edge = np.flatnonzero(np.diff(np.r_[0, (state == value).astype(int), 0]))
    return [(g[a], g[min(b, len(g) - 1)]) for a, b in zip(edge[::2], edge[1::2])]


def find_turn_signals(rec, g, yaw, moving, min_turn=6.0, after=5.0,
                      min_seconds=1.5, max_changes=60):
    """Two-bit fields where one value comes with left turns and another with right turns.

    yaw is in deg/s, positive to the left. An episode counts only if the car really turned.
    A parked car cannot turn, so sensor jumps while standing still are ignored.
    """
    yaw = np.where(moving, yaw, 0.0)
    found = []
    for can_id in np.unique(rec.ids):
        t, data = rec.frames(can_id)
        if len(data) < 20:
            continue
        bits = np.unpackbits(data, axis=1).astype(int)
        for b in range(63):
            field = bits[:, b] * 2 + bits[:, b + 1]
            if not 4 <= (field[1:] != field[:-1]).sum() <= max_changes:
                continue                               # stuck, or busy like a number
            state = hold(t, field, g)
            values, counts = np.unique(state, return_counts=True)
            if len(values) < 3:
                continue
            rest = values[counts.argmax()]
            sides = {}
            for v in values[values != rest]:
                turns = []
                for start, end in _episodes(state, v, g):
                    if end - start < min_seconds:
                        continue                       # nobody signals this briefly
                    m = np.flatnonzero((g >= start) & (g <= end + after))
                    top = m[np.abs(yaw[m]).argmax()]
                    same_turn = turns and g[top] - turns[-1][2] < after
                    if abs(yaw[top]) >= min_turn and not same_turn:
                        turns.append((float(start), float(yaw[top]), float(g[top])))
                sides[int(v)] = turns
            good = {v: x for v, x in sides.items() if len(x) >= 2}
            signs = {v: {np.sign(p) for _, p, _ in x} for v, x in good.items()}
            left = [v for v, s in signs.items() if s == {1.0}]
            right = [v for v, s in signs.items() if s == {-1.0}]
            if len(left) == 1 and len(right) == 1 and len(good) == 2:
                found.append({"id": int(can_id), "start": b, "length": 2, "rest": int(rest),
                              "left": left[0], "right": right[0],
                              "turns": sorted([(s, "left") for s, _, _ in good[left[0]]]
                                              + [(s, "right") for s, _, _ in good[right[0]]])})
    return found
