from pathlib import Path

import numpy as np

from canfinder import signals
from canfinder.data import load
from canfinder.evaluate import compare_field, read_dbc
from canfinder.integrity import find_checksum
from canfinder.pipeline import level

ROOT = Path(__file__).resolve().parent.parent
G = np.arange(0, 60, 0.05)
TRAIN = G < 40


def fake_message(value, rng):
    """12-bit number in bits 20-31, everything else constant except one noise byte."""
    data = np.zeros((len(value), 8), np.uint8)
    data[:, 2] = 0xA0 | (value >> 8)
    data[:, 3] = value & 0xFF
    data[:, 6] = rng.integers(0, 256, len(value))
    return data


def test_finds_a_planted_signal():
    rng = np.random.default_rng(0)
    speed = 60 + 20 * np.sin(G / 6) + 8 * np.sin(G / 2.3)
    value = np.round(speed / 0.05).astype(int)
    data = fake_message(value, rng)
    found = signals.find_signals(G, data, {"speed": speed}, G, TRAIN)
    f = found[0]
    assert f["start"] + f["length"] == 32
    assert abs(f["corr_test"]) > 0.999
    assert abs(f["scale"] - 0.05) < 0.001


def test_noise_is_not_accepted():
    rng = np.random.default_rng(1)
    speed = 60 + 20 * np.sin(G / 6)
    data = rng.integers(0, 256, (len(G), 8)).astype(np.uint8)
    found = signals.find_signals(G, data, {"speed": speed}, G, TRAIN)
    assert all(level(f) == "rejected" for f in found)


def test_checksum_rule_and_damaged_checksum():
    rng = np.random.default_rng(2)
    data = rng.integers(0, 256, (500, 8)).astype(np.uint8)
    data[:, 7] = (data[:, :7].astype(int).sum(1) + 0x01 + 0xD3 + 8) & 0xFF
    assert find_checksum(data, 0x1D3)["rule"] == "sum + id + length"
    data[::10, 7] ^= 1
    assert find_checksum(data, 0x1D3) is None


def test_sign_change_between_parts_is_rejected():
    assert level({"corr_train": 0.95, "corr_test": -0.95}) == "rejected"


def test_dbc_bit_positions():
    dbc = read_dbc(ROOT / "data/reference/toyota_rav4_2017.dbc")
    yaw = next(s for s in dbc[36]["signals"] if s["name"] == "YAW_RATE")
    assert (yaw["start"], yaw["length"]) == (6, 10)
    f = {"id": 36, "reference": "yaw_rate", "start": 6, "length": 10, "scale": -0.244}
    assert compare_field(f, dbc)["factor_error_pct"] < 1e-9


def test_search_code_never_reads_the_answers():
    for name in ("data", "integrity", "signals", "pipeline", "switches"):
        lines = (ROOT / f"canfinder/{name}.py").read_text(encoding="utf-8").splitlines()
        assert not any("import" in x and "evaluate" in x for x in lines)
        assert not any("read_dbc" in x or ".dbc" in x for x in lines)


def test_sample_has_no_location_or_vin():
    rec = load(ROOT / "data/rav4_60s.npz")
    assert set(rec.sensors) == {"gps_t", "gps_speed", "imu_t", "gyro", "acc_t", "acc"}
    assert not np.isin(rec.ids, (1408, 1409, 1410)).any()


def test_widen_moves_the_hidden_top_bit_out_of_the_offset():
    from canfinder.transfer import values, widen

    def message(raw):
        data = np.zeros((len(raw), 8), np.uint8)
        data[:, 0], data[:, 1] = raw >> 8, raw & 0xFF
        return data

    old = message(np.arange(8192, 12000))                 # top bit always 1
    new = message(np.arange(0, 12000))                    # top bit moves
    field = {"start": 3, "length": 13, "signed": False, "scale": 0.01, "offset": 81.92}
    fixed = widen(field, old, new)
    assert (fixed["start"], fixed["length"]) == (2, 14)
    assert np.allclose(values(fixed, new), np.arange(0, 12000) * 0.01)


def test_finds_a_planted_brake_bit_and_turn_signal():
    from canfinder.data import Recording
    from canfinder.switches import find_deceleration_switches, find_turn_signals

    g = np.arange(0, 300, 0.05)
    phase = g % 50
    change = np.where(phase < 10, -2.0, 0.5) + np.random.default_rng(3).normal(0, 0.1, len(g))
    side = np.where((g // 50) % 2 == 0, 1, 2)
    signal = np.where((phase > 20) & (phase < 28), side, 3)          # 3 means off
    yaw = np.where((phase > 24) & (phase < 28), np.where(side == 1, 15.0, -15.0), 0.0)
    data = np.zeros((len(g), 8), np.uint8)
    data[:, 0] = np.where(phase < 10, 0x20, 0)
    data[:, 3] = signal << 4
    rec, moving = Recording(g, np.full(len(g), 99), data, {}), np.ones(len(g), bool)

    pedals = find_deceleration_switches(rec, g, change, moving)
    assert [(h["id"], h["bit"]) for h in pedals[0]] == [(99, 2)]
    fields = find_turn_signals(rec, g, yaw, moving)
    assert any((f["start"], f["left"], f["right"]) == (26, 1, 2) for f in fields)
    assert find_deceleration_switches(rec, g, np.roll(change, 500), moving) == []


def test_standing_car_is_not_turning():
    from canfinder.data import Recording
    from canfinder.switches import find_turn_signals

    g = np.arange(0, 300, 0.05)
    side = np.where((g // 50) % 2 == 0, 1, 2)
    on = (g % 50 > 20) & (g % 50 < 28)
    data = np.zeros((len(g), 8), np.uint8)
    data[:, 3] = np.where(on, side, 3) << 4
    yaw = np.where(on, np.where(side == 1, 15.0, -15.0), 0.0)
    rec = Recording(g, np.full(len(g), 99), data, {})
    assert find_turn_signals(rec, g, yaw, np.zeros(len(g), bool)) == []
