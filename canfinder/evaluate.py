"""Compare the blind results with the open signal definitions (DBC file).

This is the only module that reads the answers.
"""
import re

_MSG = re.compile(r"^BO_ (\d+) (\w+)\s*:")
_SIG = re.compile(r"^\s*SG_ (\w+) : (\d+)\|(\d+)@([01])([+-]) \(([^,]+),([^)]+)\)")

# Which named signals measure the same thing as each phone reference.
SAME_QUANTITY = {
    "speed": ("WHEEL_SPEED_FR", "WHEEL_SPEED_FL", "WHEEL_SPEED_RR", "WHEEL_SPEED_RL", "SPEED"),
    "yaw_rate": ("YAW_RATE",),
    "accel_forward": ("ACCEL_X",),
    "accel_side": ("ACCEL_Y",),
}
_CHECKSUM = re.compile(r"SUM$|SM$|^SM")


def read_dbc(*paths):
    """Merge files into {id: {"name", "signals": [...]}}. Bit 0 is the first bit of byte 0."""
    out, cur = {}, None
    lines = (line for p in paths for line in open(p, encoding="utf-8", errors="ignore"))
    for line in lines:
        m = _MSG.match(line)
        if m:
            cur = out.setdefault(int(m[1]), {"name": m[2], "signals": []})
            continue
        s = _SIG.match(line)
        if s and cur is not None and s[4] == "0":           # big-endian signals only
            dbc_start, length = int(s[2]), int(s[3])
            start = dbc_start // 8 * 8 + (7 - dbc_start % 8)
            cur["signals"].append({"name": s[1], "start": start, "length": length,
                                   "signed": s[5] == "-", "factor": float(s[6]),
                                   "offset": float(s[7])})
    return out


def _overlap(f, s):
    return min(f["start"] + f["length"], s["start"] + s["length"]) - max(f["start"], s["start"])


def compare_field(field, dbc):
    msg = dbc.get(field["id"])
    if msg is None:
        return {"verdict": "not in reference"}
    hits = [s for s in msg["signals"] if _overlap(field, s) > 0]
    if not hits:
        return {"verdict": "not in reference", "message": msg["name"]}
    s = max(hits, key=lambda s: _overlap(field, s))
    same = s["name"] in SAME_QUANTITY[field["reference"]]
    out = {"verdict": "correct" if same else "other signal", "message": msg["name"],
           "signal": s["name"]}
    if same:
        end_f, end_s = field["start"] + field["length"], s["start"] + s["length"]
        # Put both scales on the same lowest bit before comparing them.
        ours = abs(field["scale"]) * 2.0 ** (end_f - end_s)
        out.update(last_bit_exact=end_f == end_s,
                   first_bit_exact=field["start"] == s["start"],
                   true_factor=s["factor"], found_factor=ours,
                   factor_error_pct=100 * abs(ours - s["factor"]) / s["factor"])
    return out


def compare_checksums(checksums, dbc, present_ids):
    """Split found checksums into documented and undocumented, and list missed ones."""
    known = {i: s["start"] // 8 for i, m in dbc.items() for s in m["signals"]
             if s["length"] == 8 and _CHECKSUM.search(s["name"])}
    found = {c["id"]: c["byte"] for c in checksums}
    return {
        "confirmed": sorted(i for i in found if known.get(i) == found[i]),
        "other_byte_than_reference": sorted(i for i in found if i in known and known[i] != found[i]),
        "undocumented": sorted(i for i in found if i not in known),
        "missed": sorted(i for i in known if i in present_ids and i not in found),
    }


def missed_signals(fields, dbc, present_ids, level="strong"):
    """Named target signals in the recording that were not found at the given level."""
    got = {(f["id"], f["signal"]) for f in fields
           if f["level"] == level and f["verdict"] == "correct"}
    targets = {n for names in SAME_QUANTITY.values() for n in names}
    return [(i, s["name"]) for i, m in sorted(dbc.items()) if i in present_ids
            for s in m["signals"] if s["name"] in targets and (i, s["name"]) not in got]
