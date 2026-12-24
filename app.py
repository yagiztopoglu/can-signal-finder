"""Streamlit app: look at each found signal next to the phone sensor."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from canfinder.data import UNITS, grid, load, references, resample
from canfinder.integrity import find_checksum
from canfinder.pipeline import TRAIN_SHARE
from canfinder.signals import decode, flip_rate

ROOT = Path(__file__).parent
BLUE, GRAY = "#2a78d6", "#8a8984"
NAMES = {"speed": "Speed", "yaw_rate": "Turning rate", "accel_forward": "Forward acceleration",
         "accel_side": "Side acceleration"}

st.set_page_config(page_title="CAN Signal Finder", layout="wide")


@st.cache_data
def recording():
    rec = load(ROOT / "data/rav4_60s.npz")
    g = grid(rec)
    return rec, g, references(rec, g)


if not (ROOT / "results/signals.csv").exists():
    st.error("No results yet. Run `python run.py` first.")
    st.stop()

rec, g, refs = recording()
table = pd.read_csv(ROOT / "results/signals.csv")
st.title("CAN Signal Finder")
st.write("Finds speed, turning rate and acceleration in a car's raw CAN messages, "
         "using only the bytes and a phone's sensors.")
signals, message, checks = st.tabs(["Found signals", "Inside a message", "Checksums"])

with signals:
    kept = table[table.level != "rejected"].reset_index(drop=True)
    labels = [f"{NAMES[r.reference]}: message {r.id}, bits {r.start}-{r.start + r.length - 1} ({r.level})"
              for r in kept.itertuples()]
    pick = st.selectbox("Signal", range(len(kept)), format_func=lambda i: labels[i])
    r = kept.loc[pick]
    a, b, c, d = st.columns(4)
    a.metric("Correlation, first 40 s", f"{abs(r.corr_train):.3f}")
    b.metric("Correlation, unseen part", f"{abs(r.corr_test):.3f}")
    c.metric("Error on unseen part", f"{r.rmse_test:.2f} {UNITS[r.reference]}")
    d.metric("Open definition says", r.signal if isinstance(r.signal, str) else "not listed")
    t, data = rec.frames(r.id)
    v = resample(t - r.lag_s, decode(data, r.start, r.length, r.signed), g)
    split = g[0] + TRAIN_SHARE * (g[-1] - g[0])
    fig = go.Figure()
    fig.add_vrect(x0=split, x1=g[-1], fillcolor=GRAY, opacity=0.12, line_width=0,
                  annotation_text="not used for fitting", annotation_position="bottom left")
    fig.add_scatter(x=g, y=refs[r.reference], name="phone sensor", line=dict(color=GRAY, width=4))
    fig.add_scatter(x=g, y=r.scale * v + r.offset, name="decoded from CAN bytes",
                    line=dict(color=BLUE, width=2))
    fig.update_layout(hovermode="x unified", height=420, margin=dict(t=30, b=10),
                      legend=dict(orientation="h", y=1.1), xaxis_title="time (s)",
                      yaxis_title=UNITS[r.reference])
    st.plotly_chart(fig, width="stretch")
    if r.verdict == "other signal":
        st.info(f"The reference file names this field {r.signal}. It moves together with "
                f"{NAMES[r.reference].lower()} but it is not the same thing.")
    st.dataframe(kept[["level", "reference", "id", "start", "length", "corr_train", "corr_test",
                       "verdict", "signal", "factor_error_pct"]].round(3), hide_index=True)

with message:
    ids = np.unique(rec.ids).tolist()
    can_id = st.selectbox("Message ID", ids, index=ids.index(36))
    t, data = rec.frames(can_id)
    st.caption(f"{len(data)} frames, about {len(data) / rec.t[-1]:.0f} per second")
    rate = flip_rate(data).reshape(8, 8) if len(data) > 1 else np.zeros((8, 8))
    heat = go.Figure(go.Heatmap(z=rate, y=[f"byte {i}" for i in range(8)], xgap=3, ygap=3,
                                colorscale=[[0, "#eeede8"], [0.5, "#86b6ef"], [1, "#1c5cab"]],
                                hovertemplate="%{y}, bit %{x}<br>changes in %{z:.0%} of frames<extra></extra>"))
    heat.update_yaxes(autorange="reversed")
    heat.update_layout(height=380, margin=dict(t=10, b=10), xaxis_title="bit in the byte")
    st.plotly_chart(heat, width="stretch")
    st.write("In a number, the right-hand bits change most. That slope is how the program finds "
             "where a field ends.")
    st.code("\n".join(row.tobytes().hex(" ") for row in data[:8]))

with checks:
    found = [c for i in np.unique(rec.ids) if (c := find_checksum(rec.frames(i)[1], int(i)))]
    st.write(f"{len(found)} messages end with a checksum, and all follow the same rule: "
             "add the data bytes, the message ID and the length, and keep the last 8 bits.")
    st.dataframe(pd.DataFrame(found), hide_index=True)
