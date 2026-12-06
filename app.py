"""Presenter page for the talk: harmful vs harmless shifts, live.

A small local web page with the notebook's main view, cut down to 3 cases:
borderline (harmful), easier (harmless) and bend (harmful).  Every number
comes from the same code as demo.ipynb (src/plots.panel_a), so both show the
same results for the same settings; only the drawing is simpler
(presenter_plots.py).

Start it from the project folder, with the project's environment active:

    python -m streamlit run app.py

Your browser opens at http://localhost:8501.  Stop it with Ctrl + C.

The page:
  * 3 buttons, one per case, and the shift strength s right below them,
  * 4 cards: the truth (did the model get worse?) and each detector's verdict,
  * one figure: the new batch on the map, and D3M's score vs its threshold,
  * a collapsed box with the alarm rates over 200 batches,
  * a collapsed "Advanced (for Q&A)" box in the sidebar with every other
    setting (other shifts, batch size, tie rule, K, temperature, batch seed).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")                      # draw pictures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from src import experiments as E, live, plots   # noqa: E402
from src.experiments import HARM_DROP            # noqa: E402
import presenter_plots as pp                     # noqa: E402

PAGE_BG = "#fff5eb"   # same as backgroundColor in .streamlit/config.toml
plt.rcParams.update({"figure.facecolor": PAGE_BG, "axes.facecolor": PAGE_BG,
                     "savefig.facecolor": PAGE_BG})

CKPT = os.path.join(HERE, "results", "checkpoints", "model_seed0.pt")
NUMBERS = os.path.join(HERE, "results", "presenter_rates.json")

# ------------------------------------------------------------------ settings
BASE = dict(live.BASE)            # the notebook's defaults: m 100, alpha 0.1, K 5000, tau 1, seed 0
KIND_NAMES = [k for _, k in live.SHIFT_OPTIONS]
KIND_LABEL = {k: label for label, k in live.SHIFT_OPTIONS}
RULE_LABEL = {k: label for label, k in live.RULES}

CASES = [   # the 3 presenter buttons
    ("1. Borderline (harmful)", dict(kind="harmful_boundary", s=0.5)),
    ("2. Easier (harmless)", dict(kind="harmless_easier", s=0.5)),
    ("3. Bend (harmful)", dict(kind="harmful_extrapolation", s=0.75)),
]
QA_CASES = [   # reachable from the Advanced box, for questions
    ("No change", dict(kind="none", s=0.0)),
    ("Lucky bend", dict(kind="harmless_luck", s=0.75)),
    ("τ = 10", dict(kind="harmful_boundary", s=0.5, tau=10.0)),
]


# ------------------------------------------------------------------ the model (loaded once)
@st.cache_resource(show_spinner="Loading the model ...")
def get_demo():
    """Load the saved seed-0 model and the stored Phi, once per server start."""
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    return live.LiveDemo(E.load_or_build_setup(0, CKPT))


@st.cache_data
def stored_rates():
    """The rates over 200 batches from results/presenter_rates.json."""
    if not os.path.exists(NUMBERS):
        return []
    d = json.load(open(NUMBERS, encoding="utf-8"))
    return [r for v in d.values() if isinstance(v, list) for r in v]


def find_stored(c):
    """Stored 200-batch rates for exactly these settings, if they exist."""
    for r in stored_rates():
        if (r["kind"] == c["kind"] and abs(r["s"] - c["s"]) < 1e-9 and r["m"] == c["m"]
                and r["K"] == c["K"] and abs(r["tau"] - c["tau"]) < 1e-9
                and abs(c["alpha"] - 0.1) < 1e-9):
            return r
    return None


def run_once(demo, c):
    """Test one batch.  The numbers come from src/plots.panel_a, exactly as in
    the notebook; its detailed figure is discarded and a simpler one drawn.
    Returns (figure, info) or (None, message)."""
    mon, msg = demo.monitor(c["K"], c["tau"], c["m"], c["exact"])
    if mon is None:
        return None, msg
    mon.gen.manual_seed(1_000_000 + c["batch_seed"])    # same settings -> same result
    mon.rng = np.random.default_rng(1_000_000 + c["batch_seed"])
    p_grid = demo.p_grid(float(c["tau"]))
    full = plots.panel_a(demo.st, mon, c["kind"], c["s"], c["m"], c["alpha"], seed=c["batch_seed"],
                         rule=c["rule"], p_grid=p_grid)
    info = full.info
    plt.close(full)
    fig = pp.live_figure(demo.st, mon, info, c["kind"], c["s"], c["m"], c["batch_seed"],
                         c["tau"], p_grid, PAGE_BG)
    return fig, info


def many_batches(demo, c, R):
    """Repeat the test on R new batches; return each detector's alarm rate."""
    mon, _ = demo.monitor(c["K"], c["tau"], c["m"], c["exact"])
    if mon is None:
        return None
    mon.gen.manual_seed(0)
    mon.rng = np.random.default_rng(0)
    Xs, ys = E.draw_batches(c["kind"], c["s"], c["m"], R, np.random.default_rng(12345))
    return E.detect(demo.st, mon, Xs, ys, c["alpha"])


# ------------------------------------------------------------------ controls
def apply_case(settings):
    """Button callback: reset every control to the defaults, then apply this case."""
    for k, v in {**BASE, **settings}.items():
        st.session_state[k] = v
    st.session_state.pop("many", None)


def advanced_controls():
    with st.sidebar.expander("Advanced (for Q&A)", expanded=False):
        cols = st.columns(len(QA_CASES))
        for col, (name, settings) in zip(cols, QA_CASES):
            col.button(name, on_click=apply_case, args=(settings,), width="stretch")
        st.selectbox("shift", KIND_NAMES, key="kind", format_func=lambda k: KIND_LABEL[k])
        st.select_slider("batch size m", options=list(E.M_GRID), key="m")
        st.slider("level α", 0.01, 0.30, step=0.01, key="alpha")
        st.radio("tie rule", [k for _, k in live.RULES], key="rule",
                 format_func=lambda k: RULE_LABEL[k], horizontal=True)
        st.selectbox("K draws", [10, 100, 1000, 5000], key="K")
        st.selectbox("temperature τ", [0.5, 1.0, 2.0, 5.0, 10.0], key="tau")
        st.slider("batch seed", 0, 50, key="batch_seed")
        st.checkbox("fast equivalent (exact engine)", key="exact")
        st.caption("Stored: K 10 or 5000, τ 1 or 10. Otherwise tick the exact engine.")


# ------------------------------------------------------------------ cards
def verdict_cards(info, c):
    harmful = info["acc"] < info["id_acc"] - HARM_DROP
    if c["rule"] == "official":
        d3m_line = f"score {info['phi']:.2f} vs threshold {info['threshold']:.2f}"
    else:
        d3m_line = f"p {info['p_value_tiefix']:.2f} vs α {c['alpha']:g}"
    cards = [("Truth", "harmful" if harmful else "harmless", None,
              f"accuracy {info['id_acc']:.2f} → {info['acc']:.2f}"),
             ("D3M", info["d3m"], info["d3m"] == harmful, d3m_line),
             ("KS", info["ks"], info["ks"] == harmful, "checks the inputs"),
             ("BBSD", info["bbsd"], info["bbsd"] == harmful, "checks the model's outputs")]
    for col, (name, verdict, right, line) in zip(st.columns(4), cards):
        with col.container(border=True):
            if right is None:                                  # the truth card
                st.subheader(f"{name}: **{verdict}**", anchor=False)
            else:
                word = ":orange[**ALARM**]" if verdict else "quiet"
                mark = ":blue[✓]" if right else ":orange[✗]"
                st.subheader(f"{name}: {word} {mark}", anchor=False)
            st.caption(line)


def rates_lines(r, rule):
    d3m = r["d3m"] if rule == "official" else r["d3m_tiefix"]
    return f"D3M **{d3m:.2f}** · KS **{r['ks']:.2f}** · BBSD **{r['bbsd']:.2f}**"


# ------------------------------------------------------------------ page
st.set_page_config(page_title="D3M live demo", layout="wide", initial_sidebar_state="collapsed")
if "kind" not in st.session_state:
    apply_case(CASES[0][1])                     # start on case 1
demo = get_demo()

st.header("Does D3M alarm only on harm?", anchor=False)

# one row: the 3 cases, then the shift strength (so everything fits on one screen)
row = st.columns([1, 1, 1, 1.6], vertical_alignment="bottom")
for col, (name, settings) in zip(row, CASES):
    col.button(name, on_click=apply_case, args=(settings,), width="stretch")
row[-1].slider("Shift strength s", 0.0, 1.0, step=0.05, key="s")
advanced_controls()
c = {k: st.session_state[k] for k in BASE}

with st.spinner("Testing this batch ..."):
    fig, info = run_once(demo, c)
if fig is None:
    st.warning(info)
    st.stop()

verdict_cards(info, c)
FIG_WIDTH = 1150   # pixels: the figure's on-screen width, so it stays moderate and fits on one screen
with st.container(horizontal=True, horizontal_alignment="center"):
    st.pyplot(fig, width=FIG_WIDTH)
plt.close(fig)

with st.expander("Over 200 batches", expanded=False):
    known = find_stored(c)
    if known:
        st.markdown("Alarm rate, stored: " + rates_lines(known, c["rule"]))
    else:
        st.markdown("No stored result for these settings.")
    if st.button("Run 50 new batches"):
        with st.spinner("Testing 50 batches ..."):
            st.session_state["many"] = (many_batches(demo, c, 50), dict(c))
    many = st.session_state.get("many")
    if many and many[0] is not None and many[1] == c:    # only if the settings still match
        st.markdown("Alarm rate, 50 new batches: " + rates_lines(many[0], c["rule"]))
