"""Run the whole experiment and write the results folder.

python run.py [recording.npz] [reference.dbc ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from canfinder.data import load
from canfinder.evaluate import compare_checksums, compare_field, missed_signals, read_dbc
from canfinder.pipeline import false_alarms, run

HERE = Path(__file__).parent


def main():
    rec_path = sys.argv[1] if len(sys.argv) > 1 else HERE / "data/rav4_60s.npz"
    dbc_paths = sys.argv[2:] or sorted((HERE / "data/reference").glob("*rav4*.dbc")) + sorted(
        (HERE / "data/reference").glob("*full*.dbc"))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    rec = load(rec_path)
    print(f"{len(rec.t)} messages, {len(np.unique(rec.ids))} IDs, {rec.t[-1]:.0f} seconds")

    checksums, fields = run(rec)                      # blind part ends here
    dbc, present = read_dbc(*dbc_paths), set(np.unique(rec.ids).tolist())
    for f in fields:
        f.update(compare_field(f, dbc))
    check = compare_checksums(checksums, dbc, present)
    alarms = false_alarms(rec, np.linspace(0.2, 0.8, 13))

    table = pd.DataFrame(fields)
    table.to_csv(out / "signals.csv", index=False)
    pd.DataFrame(checksums).to_csv(out / "checksums.csv", index=False)
    pd.DataFrame(alarms).to_csv(out / "false_alarms.csv", index=False)
    summary = {
        "messages": len(rec.t), "ids": len(present),
        "strong": int((table.level == "strong").sum()),
        "possible": int((table.level == "possible").sum()),
        "strong_by_verdict": table[table.level == "strong"].verdict.value_counts().to_dict(),
        "possible_by_verdict": table[table.level == "possible"].verdict.value_counts().to_dict(),
        "missed_at_strong_level": missed_signals(fields, dbc, present),
        "checksums": check,
        "false_alarm_runs": len(alarms),
        "false_alarms_strong": sum(a["strong"] for a in alarms),
        "false_alarms_possible": sum(a["possible"] for a in alarms),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    show = ["level", "reference", "id", "start", "length", "corr_train", "corr_test", "rmse_test",
            "verdict", "signal", "last_bit_exact", "first_bit_exact", "true_factor",
            "found_factor", "factor_error_pct"]
    print(table[table.level != "rejected"][show].round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
