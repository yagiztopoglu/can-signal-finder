"""Search every possible bit window for one that follows a reference signal.

This module only sees bytes and phone sensors. It must never read the DBC file.
"""
import numpy as np

from .data import resample

MIN_LEN, MAX_LEN = 6, 16
LAGS = np.arange(-6, 7)      # grid steps (0.05 s each)


def windows(data):
    """All big-endian windows, unsigned and signed, as {(start, length, signed): values}."""
    bits = np.unpackbits(data, axis=1).astype(np.int64)
    changing = np.flatnonzero((bits != bits[0]).any(axis=0))
    out = {}
    if not len(changing):
        return out
    for length in range(MIN_LEN, MAX_LEN + 1):
        weights = 1 << np.arange(length)[::-1]
        for start in range(0, 65 - length):
            raw = bits[:, start:start + length] @ weights
            if len(np.unique(raw)) < 6:
                continue
            out[(start, length, False)] = raw
            signed = np.where(raw >= 1 << (length - 1), raw - (1 << length), raw)
            if (signed != raw).any() and (signed == raw).any():
                out[(start, length, True)] = signed
    return out


def _corr(matrix, ref):
    m = matrix - matrix.mean(axis=1, keepdims=True)
    r = ref - ref.mean()
    den = np.sqrt((m ** 2).sum(axis=1) * (r ** 2).sum())
    return np.divide(m @ r, den, out=np.zeros(len(m)), where=den > 1e-12)


def _shift(ref, lag):
    return np.roll(ref, lag)


def search_message(t, data, refs, g, train):
    """Best window of one message for each reference, chosen on the training part only."""
    cands = windows(data)
    if not cands:
        return {}
    keys = list(cands)
    grid_vals = np.array([resample(t, cands[k], g) for k in keys])
    edge = max(abs(LAGS))
    tr = train.copy()
    tr[:edge] = False
    tr[np.flatnonzero(train)[-edge:]] = False      # keep shifted samples inside the training part
    best = {}
    for name, ref in refs.items():
        table = np.array([_corr(grid_vals[:, tr], _shift(ref, int(l))[tr]) for l in LAGS])
        strength = np.abs(table).max(axis=0)
        # Several overlapping windows fit almost equally well. Prefer the shortest one:
        # extra bits that add nothing are probably not part of the signal.
        near = np.flatnonzero(strength >= strength.max() - 0.001)
        i = min(near, key=lambda j: (keys[j][1], keys[j][2], -strength[j]))
        l = int(np.abs(table[:, i]).argmax())
        best[name] = {"key": keys[i], "corr_train": float(table[l, i]), "lag": int(LAGS[l])}
    return best


def flip_rate(data):
    """How often each bit changes from one frame to the next."""
    bits = np.unpackbits(data, axis=1)
    return (bits[1:] != bits[:-1]).mean(axis=0)


def grow(data, start, length):
    """Extend a window to its natural edges.

    In a number, lower bits change more often than higher bits. So the field goes on
    to the right while the change rate keeps rising, and to the left while it falls.
    Bits that never changed cannot be placed, so the left edge is only a lower bound.
    """
    f = flip_rate(data)
    end = start + length
    while end < 64 and end - start < MAX_LEN and f[end] > 0 and f[end] >= 0.95 * f[end - 1]:
        end += 1
    while end - start > 2 and f[end - 1] == 0:
        end -= 1
    while start > 0 and end - start < MAX_LEN and 0 < f[start - 1] <= f[start] * 1.05:
        start -= 1
    return start, end - start


def decode(data, start, length, signed):
    bits = np.unpackbits(data, axis=1).astype(np.int64)
    raw = bits[:, start:start + length] @ (1 << np.arange(length)[::-1])
    return np.where(raw >= 1 << (length - 1), raw - (1 << length), raw) if signed else raw


def _grown_field(t, data, key, ref, lag, g, train):
    """Grow the window, then keep signed or unsigned, whichever fits the training part."""
    start, length = grow(data, key[0], key[1])
    opts = []
    for signed in (False, True):
        v = resample(t, decode(data, start, length, signed), g)
        opts.append((abs(_corr(v[None, train], _shift(ref, lag)[train])[0]), not signed, signed, v))
    c, _, signed, v = max(opts, key=lambda o: (round(o[0], 4), o[1]))
    return start, length, signed, v, float(c)


def find_signals(t, data, refs, g, train, min_corr=0.7, max_fields=8):
    """All separate fields in one message that follow a reference."""
    found = []
    for name in refs:
        left = data.copy()
        for _ in range(max_fields):
            best = search_message(t, left, {name: refs[name]}, g, train).get(name)
            if best is None or abs(best["corr_train"]) < min_corr:
                break
            start, length, signed, v, c = _grown_field(
                t, data, best["key"], refs[name], best["lag"], g, train)
            result = fit_and_test(v, refs[name], best["lag"], train)
            sign = np.sign(best["corr_train"])
            found.append({"reference": name, "start": start, "length": length, "signed": signed,
                          "corr_train": float(sign * c), "lag_s": best["lag"] * 0.05, **result})
            mask = np.ones(64, np.uint8)
            mask[start:start + length] = 0
            left = left & np.packbits(mask)
    return found


def fit_and_test(values, ref, lag, train):
    """Fit scale and offset on the training part, check them on the unseen part."""
    r = _shift(ref, lag)
    edge = max(abs(LAGS))
    test = ~train
    test[-edge:] = False
    tr = train.copy()
    tr[:edge] = False
    tr[np.flatnonzero(train)[-edge:]] = False
    scale, offset = np.polyfit(values[tr], r[tr], 1)
    err = r[test] - (scale * values[test] + offset)
    c = np.corrcoef(values[test], r[test])[0, 1] if values[test].std() > 0 else 0.0
    return {"scale": float(scale), "offset": float(offset), "corr_test": float(c),
            "rmse_test": float(np.sqrt((err ** 2).mean()))}
